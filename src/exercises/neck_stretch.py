import math
from typing import Optional

from analysis.angles import head_lateral_tilt_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises.base import JointTarget, PromptTemplate, TargetPose


# Target is expressed as a DELTA from the user's calibrated neutral tilt:
# "−35° below your own natural head position" rather than "−35° in absolute
# image space." When `measure()` is called without a baseline (e.g. legacy
# tests), the delta-subtraction is skipped — same absolute behavior as before.
_NECK_TILT_TARGET_LEFT_DEG = -35.0
_NECK_TILT_TARGET_RIGHT_DEG = 35.0
_NECK_TILT_TOLERANCE_DEG = 10.0
# Smoothstep scoring curve: x1.0 within 5° of the target (keypoint jitter),
# falling smoothly to exactly x0.0 at 25° off (≈ a head that barely tilts).
_NECK_TILT_DEAD_ZONE_DEG = 5.0
_NECK_TILT_MAX_ERROR_DEG = 25.0
_HOLD_SECONDS = 25.0


_LIVE_TH = (
    "ประโยคต้นฉบับ: {instruction}\n"
    "เรียบเรียงประโยคต้นฉบับใหม่ให้เป็นกันเอง 1 ประโยคสั้น ๆ ยาวไม่เกินต้นฉบับมาก "
    "ความหมายและทิศทางต้องเหมือนเดิม ห้ามเพิ่มเนื้อหาที่ไม่มีในต้นฉบับ "
    "ตอบเฉพาะประโยคใหม่"
)

_SUMMARY_TH = (
    "ผู้ใช้ทำท่า{exercise_th}เสร็จแล้ว{measure_note}\n"
    "ข้อความต้นฉบับ: {draft}\n"
    "เรียบเรียงข้อความต้นฉบับใหม่ให้เป็นกันเอง ไม่เกิน 2 ประโยคสั้น ๆ "
    "ยาวไม่เกินต้นฉบับมาก ความหมายและทิศทางต้องเหมือนเดิม "
    "ห้ามเพิ่มเนื้อหาที่ไม่มีในต้นฉบับ ตอบเฉพาะข้อความใหม่"
)

# Not part of a neck side-stretch. Recorded runs had the coach mention nearly
# all of these. "คาง" (chin) does not match "ค้าง" (hold): the tone mark differs.
_FORBIDDEN = (
    "ขา", "เข่า", "สะโพก", "แขน", "ศอก", "มือ", "เท้า", "ลำตัว", "หลัง",
    "สะบัก", "เอว", "ท้อง", "ก้น", "ยืน", "นั่ง", "คาง", "กราม", "หมุน",
    "บิด", "ก้ม", "เงย", "ย่อ", "เอียงตัว", "ส่วนอื่น",
)  # fmt: skip

_PROMPT = PromptTemplate(
    live=_LIVE_TH,
    summary=_SUMMARY_TH,
    good_lines=(
        "ดีมากค่ะ ค้างไว้แบบนี้นะคะ",
        "หายใจเข้าออกช้า ๆ นะคะ",
        "ผ่อนไหล่สบาย ๆ ไม่ต้องเกร็งนะคะ",
    ),
    forbidden_words=_FORBIDDEN,
)
_OVER_TH = "ผ่อนศีรษะกลับมาเล็กน้อย"
_OVER_EN = "Bring your head back up a little"


# English coach (see feedback/coach_en.py). "back" is allowed: "ease back up".
_PROMPT_EN = PromptTemplate(
    live=(
        "Original line: {instruction}\n"
        "Reword the original line as one short, friendly spoken sentence, about "
        "as long as the original. Keep the same meaning and direction, add "
        "nothing that is not in the original. Reply with the new line only."
    ),
    summary=(
        "The user has finished a neck stretch.{measure_note}\n"
        "Original message: {draft}\n"
        "Reword the original message in at most three short, friendly spoken "
        "sentences, about as long as the original. Keep the score in words, the "
        "same meaning and the same direction, add nothing that is not in the "
        "original. Reply with the new message only."
    ),
    good_lines=(
        "Great, hold it just like that.",
        "Breathe slowly, in and out.",
        "Relax your shoulders.",
    ),
    nearly_done_line="Not long now, keep holding.",
    forbidden_words=(
        "leg", "legs", "knee", "knees", "hip", "hips", "arm", "arms", "elbow",
        "elbows", "hand", "hands", "foot", "feet", "torso", "trunk", "spine",
        "waist", "stomach", "core", "chest", "chin", "jaw", "stand", "sit",
        "twist", "rotate", "turn", "bend", "lean", "nod",
    ),
)  # fmt: skip


def _measure_head_lateral_tilt(
    frame: PoseFrame, baseline: Optional[BaselinePose]
) -> dict[str, float]:
    """Shared measure for both neck-stretch sides: 2D head-lateral-tilt,
    baseline-subtracted when a BaselinePose is supplied (NaN-preserving)."""
    tilt = head_lateral_tilt_2d(frame.keypoints_2d, frame.scores)
    if (
        baseline is not None
        and not math.isnan(tilt)
        and not math.isnan(baseline.head_lateral_tilt_deg)
    ):
        tilt = tilt - baseline.head_lateral_tilt_deg
    return {"head_lateral_tilt": tilt}


class NeckStretchLeft:
    name = "neck_stretch_left"
    display_th = "ยืดคอด้านซ้าย"
    target = TargetPose(
        joints=(
            JointTarget(
                name="head_lateral_tilt",
                target_deg=_NECK_TILT_TARGET_LEFT_DEG,
                tolerance_deg=_NECK_TILT_TOLERANCE_DEG,
                dead_zone_deg=_NECK_TILT_DEAD_ZONE_DEG,
                max_error_deg=_NECK_TILT_MAX_ERROR_DEG,
                detail_th="เอียงศีรษะไปทางซ้ายอีกนิด",
                over_detail_th=_OVER_TH,
                detail_en="Tilt your head a little more to the left",
                over_detail_en=_OVER_EN,
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        # Neck-tilt-2d uses nose + shoulders, which are reliable in front and
        # three-quarter views. Side view collapses both shoulders onto one
        # point and makes the lateral reference degenerate, so refuse to score.
        valid_views=(CameraView.FRONT, CameraView.THREE_QUARTER),
    )
    prompt = _PROMPT
    prompt_en = _PROMPT_EN

    def measure(
        self,
        frame: PoseFrame,
        baseline: Optional[BaselinePose] = None,
    ) -> dict[str, float]:
        return _measure_head_lateral_tilt(frame, baseline)


class NeckStretchRight:
    name = "neck_stretch_right"
    display_th = "ยืดคอด้านขวา"
    target = TargetPose(
        joints=(
            JointTarget(
                name="head_lateral_tilt",
                target_deg=_NECK_TILT_TARGET_RIGHT_DEG,
                tolerance_deg=_NECK_TILT_TOLERANCE_DEG,
                dead_zone_deg=_NECK_TILT_DEAD_ZONE_DEG,
                max_error_deg=_NECK_TILT_MAX_ERROR_DEG,
                detail_th="เอียงศีรษะไปทางขวาอีกนิด",
                over_detail_th=_OVER_TH,
                detail_en="Tilt your head a little more to the right",
                over_detail_en=_OVER_EN,
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=(CameraView.FRONT, CameraView.THREE_QUARTER),
    )
    prompt = _PROMPT
    prompt_en = _PROMPT_EN

    def measure(
        self,
        frame: PoseFrame,
        baseline: Optional[BaselinePose] = None,
    ) -> dict[str, float]:
        return _measure_head_lateral_tilt(frame, baseline)
