from typing import Optional

from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import PromptTemplate, TargetPose
from exercises.front_hand_stretch import _arm_joints, _measure_arm, _VALID_VIEWS

_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)


class BackHandStretchLeft:
    name = "back_hand_stretch_left"
    display_th = "ยืดข้อมือด้านหลัง (ซ้าย)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนซ้ายให้ตรง คว่ำมือลง", "ยกแขนซ้ายขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "left")


class BackHandStretchRight:
    name = "back_hand_stretch_right"
    display_th = "ยืดข้อมือด้านหลัง (ขวา)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนขวาให้ตรง คว่ำมือลง", "ยกแขนขวาขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "right")
