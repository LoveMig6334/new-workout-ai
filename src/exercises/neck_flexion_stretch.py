from typing import Optional

from analysis.angles import neck_flexion_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Chin-to-chest flexion. neck_flexion_2d reads the ear-forward-of-shoulder angle,
# which is only visible from three-quarter / side framing -- pure front collapses
# the signal (same constraint as the CVA metric). Target 35 deg forward flexion
# with 15 deg tolerance => in-target when flexion >= ~20 deg.
_FLEXION_TARGET_DEG = 35.0
_FLEXION_TOLERANCE_DEG = 15.0
_HOLD_SECONDS = 25.0


class NeckFlexionStretch:
    name = "neck_flexion_stretch"
    display_th = "ก้มคอไปด้านหน้า"
    target = TargetPose(
        joints=(
            JointTarget(
                name="neck_flexion",
                target_deg=_FLEXION_TARGET_DEG,
                tolerance_deg=_FLEXION_TOLERANCE_DEG,
                detail_th="ก้มคางลงหาอกอีกนิด",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side=None,
        valid_views=(CameraView.THREE_QUARTER, CameraView.SIDE),
    )
    prompt = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return {
            "neck_flexion": neck_flexion_2d(
                frame.keypoints_2d, frame.scores, side="auto"
            )
        }
