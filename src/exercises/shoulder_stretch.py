from typing import Optional

from analysis.angles import cross_body_adduction_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Small adduction angle = arm pulled well across the chest. Target 20 deg with a
# 20 deg tolerance => in-target whenever the angle is <= 40 deg.
_ADDUCTION_TARGET_DEG = 20.0
_ADDUCTION_TOLERANCE_DEG = 20.0
_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)
# Cross-body adduction reads off the shoulder line; side view collapses it.
_VALID_VIEWS = (CameraView.FRONT, CameraView.THREE_QUARTER)


def _measure(frame: PoseFrame, side: str) -> dict[str, float]:
    return {
        "cross_body_adduction": cross_body_adduction_2d(
            frame.keypoints_2d, frame.scores, side=side
        )
    }


class ShoulderStretchLeft:
    name = "shoulder_stretch_left"
    display_th = "ยืดไหล่ด้านซ้าย"
    target = TargetPose(
        joints=(
            JointTarget(
                name="cross_body_adduction",
                target_deg=_ADDUCTION_TARGET_DEG,
                tolerance_deg=_ADDUCTION_TOLERANCE_DEG,
                detail_th="ดึงแขนซ้ายเข้าหาลำตัวให้มากขึ้นอีกนิด",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure(frame, "left")


class ShoulderStretchRight:
    name = "shoulder_stretch_right"
    display_th = "ยืดไหล่ด้านขวา"
    target = TargetPose(
        joints=(
            JointTarget(
                name="cross_body_adduction",
                target_deg=_ADDUCTION_TARGET_DEG,
                tolerance_deg=_ADDUCTION_TOLERANCE_DEG,
                detail_th="ดึงแขนขวาเข้าหาลำตัวให้มากขึ้นอีกนิด",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure(frame, "right")
