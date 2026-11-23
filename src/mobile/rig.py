"""Pose downlink for the phone (plan 4.4) + the neck-stretch guide line.

The engine scores keypoints in its own frame: the uplinked JPEG turned upright
(`rotate_frame`) and letterboxed to `EngineConfig.width/height`. The phone draws
over its camera preview, so keypoints go back through the letterbox into
normalized coordinates of the *upright, unmirrored* uplink frame
(`space: "upright_norm"`); the phone rotates/mirrors them onto its preview.

The guide is computed here, next to the angle definitions it must agree with:
for `head_lateral_tilt_2d` (angle of shoulder-mid → nose against image-up,
lateral axis = the body's own shoulder vector) the tip sits at the absolute
angle `target + baseline` from the shoulder midpoint — so a nose on the tip
measures exactly the target, and only the shoulders are needed to draw it.

Pure (numpy only): no sockets, no OpenCV, no engine imports.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from mobile.protocol import FrameHeader, _num

# COCO-17 indices (mirrors analysis.angles; not imported to keep this module
# independent of the analysis package's import graph).
NOSE, L_SHOULDER, R_SHOULDER = 0, 5, 6
SCORE_THRESHOLD = 0.3
GUIDE_PHASES = frozenset({"countdown", "hold"})
GUIDE_EXERCISE_PREFIX = "neck_stretch"
_NO_NOSE_LENGTH = 0.9  # × shoulder width, when the nose is not confident


def upright_size(header: FrameHeader) -> tuple[int, int]:
    """(width, height) of the uplinked frame once `rotate_frame` stood it up."""
    if header.rotation in (90, 270):
        return header.height, header.width
    return header.width, header.height


def engine_to_upright_norm(
    pts: np.ndarray, upright_w: int, upright_h: int, engine_w: int, engine_h: int
) -> np.ndarray:
    """Invert `camera.frames.letterbox` (same rounding) and normalize to [0, 1]
    of the upright uplink frame."""
    pts = np.asarray(pts, dtype=np.float64)
    if (upright_w, upright_h) == (engine_w, engine_h):
        return pts / np.array([upright_w, upright_h], dtype=np.float64)
    scale = min(engine_w / upright_w, engine_h / upright_h)
    new_w, new_h = max(1, round(upright_w * scale)), max(1, round(upright_h * scale))
    x0, y0 = (engine_w - new_w) // 2, (engine_h - new_h) // 2
    return (pts - np.array([x0, y0])) / np.array([new_w, new_h], dtype=np.float64)


def neck_guide(
    kps: np.ndarray,
    scores: Optional[np.ndarray],
    target_deg: Optional[float],
    baseline_deg: Optional[float],
    tolerance_deg: Optional[float],
) -> Optional[dict[str, Any]]:
    """Target head line for the lateral neck stretch, in `kps`' pixel space:
    `origin` (shoulder midpoint) → `tip` at the target tilt, plus `lo`/`hi` at
    ± tolerance. None when the shoulders or the target are missing."""
    if target_deg is None or not math.isfinite(target_deg):
        return None

    def ok(i: int) -> bool:
        return bool(
            np.all(np.isfinite(kps[i]))
            and (scores is None or scores[i] >= SCORE_THRESHOLD)
        )

    if not (ok(L_SHOULDER) and ok(R_SHOULDER)):
        return None
    l_sh, r_sh = kps[L_SHOULDER].astype(np.float64), kps[R_SHOULDER].astype(np.float64)
    shoulder_dx = float(r_sh[0] - l_sh[0])
    if abs(shoulder_dx) < 1e-6:
        return None
    origin = (l_sh + r_sh) / 2.0
    side = 1.0 if shoulder_dx > 0 else -1.0
    if ok(NOSE):
        length = float(np.linalg.norm(kps[NOSE] - origin))
    else:
        length = _NO_NOSE_LENGTH * float(np.linalg.norm(r_sh - l_sh))
    base = target_deg + (
        baseline_deg
        if baseline_deg is not None and math.isfinite(baseline_deg)
        else 0.0
    )
    tol = (
        tolerance_deg
        if tolerance_deg is not None and math.isfinite(tolerance_deg)
        else 0.0
    )

    def point(theta_deg: float) -> list[float]:
        # Inverse of head_lateral_tilt_2d: (lateral, up) = L·(sin θ, cos θ);
        # image dx = lateral · side, dy = −up (image y grows down).
        t = math.radians(theta_deg)
        return [
            float(origin[0] + length * math.sin(t) * side),
            float(origin[1] - length * math.cos(t)),
        ]

    return {
        "origin": [float(origin[0]), float(origin[1])],
        "tip": point(base),
        "lo": point(base - tol),
        "hi": point(base + tol),
    }


def _norm_pts(pts: np.ndarray, size: tuple[int, int], engine: tuple[int, int]) -> list:
    out = engine_to_upright_norm(pts, size[0], size[1], engine[0], engine[1])
    return [
        [_num(x, 4), _num(y, 4)] if math.isfinite(x) and math.isfinite(y) else None
        for x, y in out.tolist()
    ]


def pose_message(snapshot: Any, header: Optional[FrameHeader]) -> Optional[dict]:
    """`{"t":"pose", …}` for the phone's rig overlay, or None when there is no
    pose or no uplink frame to map it into. `header` is the frame the engine
    last read (its size + rotation define the phone's coordinate space)."""
    pose = snapshot.pose
    if header is None or not pose.ok or pose.keypoints is None:
        return None
    kps = np.asarray(pose.keypoints, dtype=np.float64)
    scores = None if pose.scores is None else np.asarray(pose.scores, dtype=np.float64)
    cam = snapshot.camera
    engine = (int(cam.frame_w), int(cam.frame_h))
    if engine[0] <= 0 or engine[1] <= 0:
        return None
    size = upright_size(header)

    guide = None
    s = snapshot.scoring
    if snapshot.routine.phase in GUIDE_PHASES and (s.exercise_name or "").startswith(
        GUIDE_EXERCISE_PREFIX
    ):
        g = neck_guide(kps, scores, s.target_deg, s.baseline_tilt_deg, s.tolerance_deg)
        if g is not None:
            pts = _norm_pts(
                np.array([g["origin"], g["tip"], g["lo"], g["hi"]]), size, engine
            )
            guide = {
                "origin": pts[0],
                "tip": pts[1],
                "lo": pts[2],
                "hi": pts[3],
                "tolerance_deg": _num(s.tolerance_deg, 1),
                "in_target": bool(s.in_target),
            }

    return {
        "t": "pose",
        "seq": snapshot.seq,
        "space": "upright_norm",
        "kps": _norm_pts(kps, size, engine),
        "scores": [
            _num(v, 3)
            for v in (scores.tolist() if scores is not None else [None] * len(kps))
        ],
        "guide": guide,
    }
