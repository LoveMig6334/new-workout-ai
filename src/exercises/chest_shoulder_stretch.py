from typing import Optional

from analysis.angles import shoulder_protraction_ratio_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Chest opening / scapular retraction widens apparent shoulder width from a
# frontal camera, so the ratio (current width / baseline width) rises above 1.
# Target 1.12 with 0.06 tolerance => in-target when ratio >= ~1.06. This is a
# coarse signal (the only frontal cue COCO-17 offers for chest opening); the
# value is a unitless ratio carried in the generic `target_deg` field.
_RATIO_TARGET = 1.12
_RATIO_TOLERANCE = 0.06
_HOLD_SECONDS = 25.0


class ChestShoulderStretch:
    name = "chest_shoulder_stretch"
    display_th = "ยืดอกและไหล่"
    target = TargetPose(
        joints=(
            JointTarget(
                name="shoulder_protraction_ratio",
                target_deg=_RATIO_TARGET,
                tolerance_deg=_RATIO_TOLERANCE,
                detail_th="เปิดอกและดึงไหล่ไปด้านหลังให้มากขึ้น",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side=None,
        valid_views=(CameraView.FRONT,),
    )
    prompt = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        width = baseline.shoulder_width_px if baseline is not None else 0.0
        return {
            "shoulder_protraction_ratio": shoulder_protraction_ratio_2d(
                frame.keypoints_2d, frame.scores, baseline_width_px=width
            )
        }
