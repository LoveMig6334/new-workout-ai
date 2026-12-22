"""Generic scorer for timed-hold exercises. Exercise-agnostic — reads a
TargetPose and measured joint angles.

Scoring is one curve: every measured frame gets a multiplier in [0, 1] from a
smoothstep falloff on |measured - target| (x1.0 inside the joint's dead zone,
exactly x0.0 at its max error), and a set's score is 100x the time-weighted
mean multiplier over the hold — after a short grace period while the user
moves into the pose. `score_frame`'s in/out-of-tolerance verdict is kept for
the live UI, drift counting and the coach's hints; it no longer feeds the score.
"""

import math
from dataclasses import dataclass
from typing import Optional

from analysis.types import HoldAnalysis, RuleViolation
from exercises.base import JointTarget, TargetPose


def direction_of(joint: JointTarget, measured_deg: float) -> str:
    """ "over" when the joint went past its target (away from neutral), else
    "short"."""
    sign = -1.0 if joint.target_deg < 0 else 1.0
    return "over" if (measured_deg - joint.target_deg) * sign > 0 else "short"


def hint_for(joint: JointTarget, direction: str) -> str:
    if direction == "over" and joint.over_detail_th:
        return joint.over_detail_th
    return joint.detail_th


def score_frame(
    target: TargetPose,
    measured: dict[str, float],
) -> tuple[bool, list[RuleViolation]]:
    """Per-frame check: is the current pose within tolerance for every declared joint?

    Returns (in_target, violations). FSM consumes the bool; live LLM
    consumes the violations.

    A missing or NaN joint angle counts as out-of-target with severity 1.0.
    """
    violations: list[RuleViolation] = []
    in_target = True
    for j in target.joints:
        m = measured.get(j.name)
        if m is None or math.isnan(m):
            in_target = False
            violations.append(RuleViolation(j.name, 1.0, j.detail_th))
            continue
        deviation = abs(m - j.target_deg)
        if deviation > j.tolerance_deg:
            in_target = False
            # Severity ramps from 0 at the tolerance edge to 1.0 at 2x tolerance.
            severity = min(
                1.0, (deviation - j.tolerance_deg) / max(j.tolerance_deg, 1e-6)
            )
            direction = direction_of(j, m)
            violations.append(
                RuleViolation(j.name, severity, hint_for(j, direction), direction)
            )
    return in_target, violations


def smoothstep_multiplier(error: float, dead_zone: float, max_error: float) -> float:
    """1.0 for |error| <= dead_zone, smoothstep down to exactly 0.0 at
    |error| >= max_error. NaN in -> NaN out."""
    if math.isnan(error):
        return float("nan")
    span = max(max_error - dead_zone, 1e-6)
    x = min(1.0, max(0.0, (abs(error) - dead_zone) / span))
    return 1.0 - (3.0 * x * x - 2.0 * x * x * x)


def frame_multiplier(target: TargetPose, measured: dict[str, float]) -> float:
    """Mean smoothstep multiplier over the target's joints for one frame.
    NaN when any joint is missing/NaN (the frame is unmeasurable, not wrong)."""
    values = []
    for j in target.joints:
        m = measured.get(j.name)
        if m is None or math.isnan(m):
            return float("nan")
        values.append(smoothstep_multiplier(m - j.target_deg, j.dead_zone, j.max_error))
    return sum(values) / len(values) if values else float("nan")


MIN_VALID_RATIO = 0.7
"""A set whose measurable time is below this fraction of its scored window is
flagged `measurable=False` (the score is computed from too little evidence)."""


@dataclass
class HoldAccumulator:
    """Time-weighted mean of the per-frame multiplier over one hold.

    Scoring starts at the first frame whose multiplier reaches
    `start_threshold` (the user got into the stretch) or once `grace_s` of hold
    time has passed, whichever comes first — so the seconds spent moving into
    the pose after the start cue don't count. Unmeasurable (NaN) frames after
    that point widen the window but not the mean; they lower `valid_ratio`.
    """

    grace_s: float = 3.0
    start_threshold: float = 0.5
    elapsed_s: float = 0.0
    scoring: bool = False
    window_s: float = 0.0
    valid_s: float = 0.0
    weighted_sum: float = 0.0

    def add(self, dt: float, multiplier: float) -> None:
        self.elapsed_s += dt
        valid = not math.isnan(multiplier)
        if not self.scoring:
            reached = valid and multiplier >= self.start_threshold
            if not (reached or self.elapsed_s >= self.grace_s):
                return
            self.scoring = True
        self.window_s += dt
        if valid:
            self.valid_s += dt
            self.weighted_sum += multiplier * dt

    @property
    def mean(self) -> float:
        return self.weighted_sum / self.valid_s if self.valid_s > 0 else 0.0

    @property
    def valid_ratio(self) -> float:
        return self.valid_s / self.window_s if self.window_s > 0 else 0.0


def score_hold(
    exercise_name: str,
    target: TargetPose,
    acc: HoldAccumulator,
    in_target_ms: int,
    drift_count: int,
    max_severity_seen: dict[str, float],
    directions: Optional[dict[str, str]] = None,
) -> HoldAnalysis:
    """Set score = round(100 x time-weighted mean multiplier). `in_target_ms`,
    `drift_count` and the worst per-joint severities are carried through as
    observations for the coach and the UI; they do not change the score.
    `directions` says, per joint, which way it was mostly off ("short"/"over")
    so the hint matches; without it the "short" hint is used."""
    joints = {j.name: j for j in target.joints}
    directions = directions or {}
    violations = [
        RuleViolation(
            name=jn,
            severity=sev,
            detail_th=(
                hint_for(joints[jn], directions.get(jn, "")) if jn in joints else ""
            ),
            direction=directions.get(jn, ""),
        )
        for jn, sev in max_severity_seen.items()
        if sev > 0.05
    ]
    mean = acc.mean
    return HoldAnalysis(
        exercise_name=exercise_name,
        score=int(round(100 * mean)),
        violations=violations,
        in_target_ms=int(in_target_ms),
        drift_count=int(drift_count),
        mean_multiplier=mean,
        valid_ratio=acc.valid_ratio,
        measurable=acc.valid_ratio >= MIN_VALID_RATIO,
    )
