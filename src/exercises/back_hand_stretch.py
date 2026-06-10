from typing import Optional

from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import PromptTemplate, TargetPose
from exercises.front_hand_stretch import _arm_joints, _measure_arm, _VALID_VIEWS

_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)
# Back-hand correct reps measure a slightly straighter elbow than front-hand
# (median ~135 deg vs ~125 deg) — see the re-tune note in front_hand_stretch.py.
_ELBOW_TARGET_DEG = 135.0


class BackHandStretchLeft:
    name = "back_hand_stretch_left"
    display_th = "ยืดข้อมือด้านหลัง (ซ้าย)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนซ้ายให้ตรง คว่ำมือลง", _ELBOW_TARGET_DEG),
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
        joints=_arm_joints("เหยียดแขนขวาให้ตรง คว่ำมือลง", _ELBOW_TARGET_DEG),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "right")
