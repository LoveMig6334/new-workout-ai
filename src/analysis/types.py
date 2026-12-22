from dataclasses import dataclass
from enum import Enum
from typing import Optional
import numpy as np


@dataclass
class PoseFrame:
    timestamp: float
    keypoints_2d: np.ndarray  # shape (17, 2) COCO-17
    scores: np.ndarray  # shape (17,)
    frame_shape: tuple[int, int]  # (H, W)
    keypoints_3d: Optional[np.ndarray] = (
        None  # shape (17, 3) when MotionBERT result is attached
    )
    attention: Optional[np.ndarray] = None  # shape (H, W) heatmap from RTMPose


@dataclass
class RuleViolation:
    name: str
    severity: float  # 0.0 .. 1.0
    detail_th: str  # short Thai phrase, used in LLM prompt as a hint
    direction: str = ""  # "short" of the target | "over" it | "" (unmeasured)


class HoldState(Enum):
    IDLE = "idle"
    ENTERING = "entering"
    HOLDING = "holding"
    DRIFTED = "drifted"
    COMPLETE = "complete"


@dataclass
class HoldAnalysis:
    exercise_name: str
    score: int  # 0..100 = round(100 * mean_multiplier)
    violations: list[RuleViolation]
    in_target_ms: int  # informational: time inside the tolerance band
    drift_count: int  # informational: in-band -> out-of-band transitions
    mean_multiplier: float = 0.0  # time-weighted mean smoothstep multiplier
    valid_ratio: float = 1.0  # measured time / scored window
    measurable: bool = True  # False when too few frames could be measured
    title_th: str = ""  # overrides the exercise name (the two-sided session)
    language: str = "th"  # what the coach answers in: "th" | "en"


@dataclass
class LiveSnapshot:
    exercise_name: str
    state: HoldState
    progress_ratio: float  # 0.0 .. 1.0
    current_violations: list[RuleViolation]
    remaining_s: Optional[float] = None  # hold time left, None = unknown
    turn: int = 0  # nth coaching line of this set; rotates the on-target lines
    language: str = "th"  # what the coach answers in: "th" | "en"
