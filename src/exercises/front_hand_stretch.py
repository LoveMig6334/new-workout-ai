from typing import Optional

from analysis.angles import elbow_extension_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Both hand stretches score a SINGLE joint: elbow extension. Targets were
# re-tuned empirically against the validation set (data/validation_set/5_* for
# front, 6_* for back) on 2026-06-11 — see
# docs/evaluation/2026-06-11-scoring-accuracy-investigation.md.
#
# Correct front-hand reps measure elbow ~125 deg (median) and back-hand ~135 deg
# via elbow_extension_2d on real keypoints — NOT the geometric 180 of a perfectly
# straight arm (perspective + keypoint noise pull it down). Re-centering on the
# observed correct-pose median lifted cat_100 in-band 20% -> ~70-77% and cat_0
# (wrong) 45% -> ~70-75%.
#
# The former `arm_elevation` joint was DROPPED: across all three quality bands it
# failed to discriminate (wrong poses were elevated as high as, or higher than,
# correct ones), so it only diluted the strong elbow signal. The flexor (front)
# vs extensor (back) difference — invisible to COCO-17, which has no hand
# keypoints — is conveyed by coaching text only.
_ELBOW_TARGET_DEG = 125.0
_ELBOW_TOLERANCE_DEG = 35.0
_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)
_VALID_VIEWS = (CameraView.FRONT, CameraView.THREE_QUARTER)


def _arm_joints(
    elbow_hint: str,
    elbow_target_deg: float = _ELBOW_TARGET_DEG,
    elbow_tolerance_deg: float = _ELBOW_TOLERANCE_DEG,
) -> tuple[JointTarget, ...]:
    return (
        JointTarget(
            name="elbow_extension",
            target_deg=elbow_target_deg,
            tolerance_deg=elbow_tolerance_deg,
            detail_th=elbow_hint,
        ),
    )


def _measure_arm(frame: PoseFrame, side: str) -> dict[str, float]:
    return {
        "elbow_extension": elbow_extension_2d(
            frame.keypoints_2d, frame.scores, side=side
        ),
    }


class FrontHandStretchLeft:
    name = "front_hand_stretch_left"
    display_th = "ยืดข้อมือด้านหน้า (ซ้าย)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนซ้ายให้ตรง"),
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
        joints=_arm_joints("เหยียดแขนขวาให้ตรง"),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "right")
