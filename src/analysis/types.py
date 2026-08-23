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


class HoldState(Enum):
    IDLE = "idle"
    ENTERING = "entering"
    HOLDING = "holding"
    DRIFTED = "drifted"
    COMPLETE = "complete"


@dataclass
class HoldAnalysis:
    exercise_name: str
    score: int  # 0..100
    components: dict[str, int]  # duration / precision / stability
    violations: list[RuleViolation]
    in_target_ms: int
    drift_count: int


@dataclass
class LiveSnapshot:
    exercise_name: str
    state: HoldState
    progress_ratio: float  # 0.0 .. 1.0
    current_violations: list[RuleViolation]
