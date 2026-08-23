"""COCO-17 skeleton + tilt-reference overlay, drawn at the frame's own
resolution. Ported from the OpenCV `screens.draw_skeleton_overlay` so the
Streamlit UI shows the same rig the desktop demo did."""

from __future__ import annotations

import cv2
import numpy as np

from analysis.angles import (
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
)

__all__ = [
    "SKELETON",
    "H36M_BONES",
    "draw_pose_overlay",
    "h36m_joint_confidences",
]

# COCO-17 bones. Public name on purpose: notebooks and CLAUDE.md referred to
# `render.SKELETON`; `render.py` is deleted in Task 15 and `engine.overlay.SKELETON`
# is the replacement (same pairs, same order).
SKELETON = [
    (5, 7),
    (7, 9),  # left arm
    (6, 8),
    (8, 10),  # right arm
    (5, 6),  # shoulders
    (5, 11),
    (6, 12),  # torso
    (11, 12),  # hips
    (11, 13),
    (13, 15),  # left leg
    (12, 14),
    (14, 16),  # right leg
]

# H36M-17 bones, for the 3-D rig plot.
H36M_BONES = [
    (0, 1),
    (1, 2),
    (2, 3),  # right leg
    (0, 4),
    (4, 5),
    (5, 6),  # left leg
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),  # pelvis -> spine -> thorax -> neck -> head
    (8, 11),
    (11, 12),
    (12, 13),  # left arm
    (8, 14),
    (14, 15),
    (15, 16),  # right arm
]

_BONE_BGR = (255, 200, 0)
_JOINT_BGR = (0, 255, 0)
_SHOULDER_BGR = (0, 180, 255)
_TILT_BGR = (60, 60, 255)


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    kps: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.3,
    mirror: bool = True,
) -> np.ndarray:
    """Return a copy of `frame_bgr` with the COCO-17 rig, the shoulder line and
    the mid-shoulder->nose tilt reference drawn on it.

    `kps` are frame-pixel coordinates. `mirror=True` produces the selfie view the
    user expects. The rig is always rasterized on the *unmirrored* frame with the
    raw keypoints and the finished canvas is flipped at the end: cv2.line/circle
    with LINE_AA are not symmetric under pre-mirrored coordinates (the flip of a
    drawing is not the drawing of the flipped coordinates, by up to a pixel), so
    flipping pixels afterwards is the only way to keep geometry and pixels exactly
    aligned with `encode.mirror(frame)`.
    """
    canvas = frame_bgr.copy()
    disp = kps

    for a, b in SKELETON:
        if scores[a] < threshold or scores[b] < threshold:
            continue
        cv2.line(
            canvas,
            (int(disp[a, 0]), int(disp[a, 1])),
            (int(disp[b, 0]), int(disp[b, 1])),
            _BONE_BGR,
            2,
            cv2.LINE_AA,
        )
    for i in range(disp.shape[0]):
        if scores[i] < threshold:
            continue
        cv2.circle(
            canvas, (int(disp[i, 0]), int(disp[i, 1])), 4, _JOINT_BGR, -1, cv2.LINE_AA
        )

    if (
        scores[NOSE] >= threshold
        and scores[L_SHOULDER] >= threshold
        and scores[R_SHOULDER] >= threshold
    ):
        ls, rs, n = disp[L_SHOULDER], disp[R_SHOULDER], disp[NOSE]
        mid = (ls + rs) / 2.0
        cv2.line(
            canvas,
            (int(ls[0]), int(ls[1])),
            (int(rs[0]), int(rs[1])),
            _SHOULDER_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (int(mid[0]), int(mid[1])),
            (int(n[0]), int(n[1])),
            _TILT_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas, (int(mid[0]), int(mid[1])), 5, _SHOULDER_BGR, -1, cv2.LINE_AA
        )
    if mirror:
        canvas = np.ascontiguousarray(canvas[:, ::-1])
    return canvas


def h36m_joint_confidences(scores) -> np.ndarray:
    """Map COCO-17 confidences (17,) to per-H36M-17-joint confidences (17,),
    mirroring the synthesis rules in pose3d.coco17_to_h36m17."""
    out = np.zeros(17, dtype=np.float32)
    out[0] = float(min(scores[L_HIP], scores[R_HIP]))  # pelvis
    out[1] = float(scores[R_HIP])
    out[2] = float(scores[R_KNEE])
    out[3] = float(scores[R_ANKLE])
    out[4] = float(scores[L_HIP])
    out[5] = float(scores[L_KNEE])
    out[6] = float(scores[L_ANKLE])
    out[7] = float(
        min(scores[L_SHOULDER], scores[R_SHOULDER], scores[L_HIP], scores[R_HIP])
    )  # spine
    out[8] = float(min(scores[L_SHOULDER], scores[R_SHOULDER]))  # thorax
    out[9] = float(scores[NOSE])  # neck
    out[10] = float(scores[NOSE])  # head
    out[11] = float(scores[L_SHOULDER])
    out[12] = float(scores[L_ELBOW])
    out[13] = float(scores[L_WRIST])
    out[14] = float(scores[R_SHOULDER])
    out[15] = float(scores[R_ELBOW])
    out[16] = float(scores[R_WRIST])
    return out
