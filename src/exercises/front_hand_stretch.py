from typing import Optional

from analysis.angles import arm_elevation_2d, elbow_extension_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Both hand stretches check the same arm geometry: arm extended straight
# (elbow ~165 deg, tol 20 -> in-target 145..185) and raised to ~shoulder height
# (elevation ~90 deg, tol 25 -> in-target 65..115). COCO-17 has no hand
# keypoints, so the flexor (front) vs extensor (back) difference is conveyed by
# coaching text only -- see the design spec, section 4.
_ELBOW_TARGET_DEG = 165.0
_ELBOW_TOLERANCE_DEG = 20.0
_ELEVATION_TARGET_DEG = 90.0
_ELEVATION_TOLERANCE_DEG = 25.0
_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)
_VALID_VIEWS = (CameraView.FRONT, CameraView.THREE_QUARTER)


def _arm_joints(elbow_hint: str, elevation_hint: str) -> tuple[JointTarget, ...]:
    return (
        JointTarget(
            name="elbow_extension",
            target_deg=_ELBOW_TARGET_DEG,
            tolerance_deg=_ELBOW_TOLERANCE_DEG,
            detail_th=elbow_hint,
        ),
        JointTarget(
            name="arm_elevation",
            target_deg=_ELEVATION_TARGET_DEG,
            tolerance_deg=_ELEVATION_TOLERANCE_DEG,
            detail_th=elevation_hint,
        ),
    )


def _measure_arm(frame: PoseFrame, side: str) -> dict[str, float]:
    return {
        "elbow_extension": elbow_extension_2d(
            frame.keypoints_2d, frame.scores, side=side
        ),
        "arm_elevation": arm_elevation_2d(
            frame.keypoints_2d, frame.scores, side=side
        ),
    }


class FrontHandStretchLeft:
    name = "front_hand_stretch_left"
    display_th = "ยืดข้อมือด้านหน้า (ซ้าย)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนซ้ายให้ตรง", "ยกแขนซ้ายขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "left")


class FrontHandStretchRight:
    name = "front_hand_stretch_right"
    display_th = "ยืดข้อมือด้านหน้า (ขวา)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนขวาให้ตรง", "ยกแขนขวาขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "right")
