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

Accuracy grading (`guide_level`): the error is the baseline-relative measured
tilt minus the target, the same quantity the scorer (`analysis.rules_hold`)
turns into a smoothstep multiplier. Three bands, so the line says *how close*,
not just pass/fail. When the engine publishes the curve bounds
(`ScoringStage.dead_zone_deg` / `max_error_deg`) the bands follow the curve:

    |error| <= dead_zone                      -> "good"  (green: scores x1.0)
    |error| <= (dead_zone + max_error) / 2    -> "near"  (yellow: still >= x0.5)
    otherwise / no measurement                -> "off"   (red: below x0.5)

(neck stretch: 5° / 15°). Without them it falls back to the tolerance bands
(`GOOD_FRACTION * tolerance` / `tolerance`). The yellow wedge the phone draws
(`lo`/`hi`) and the green one (`good_lo`/`good_hi`) sit on the same edges.

The pose message only grades the HOLD: during the countdown the guide is sent
with `level: "neutral"` (drawn white) — it shows where to go, not a verdict.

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
GRADED_PHASES = frozenset({"hold"})
NEUTRAL = "neutral"
GUIDE_EXERCISE_PREFIX = "neck_stretch"
_NO_NOSE_LENGTH = 0.9  # × shoulder width, when the nose is not confident
GOOD_FRACTION = 0.5  # inner "on the line" band, as a fraction of the tolerance
LEVELS = ("good", "near", "off")


def _finite(v: Optional[float]) -> bool:
    return v is not None and math.isfinite(v)


def guide_bands(
    tolerance_deg: Optional[float],
    dead_zone_deg: Optional[float] = None,
    max_error_deg: Optional[float] = None,
) -> tuple[float, float]:
    """(good, near) half-widths in degrees: the scoring curve's dead zone and
    its x0.5 midpoint when both bounds are known, else the tolerance bands."""
    if _finite(dead_zone_deg) and _finite(max_error_deg):
        dz, emax = abs(dead_zone_deg), abs(max_error_deg)
        return dz, (dz + emax) / 2.0
    tol = abs(tolerance_deg) if _finite(tolerance_deg) else 0.0
    return GOOD_FRACTION * tol, tol


def guide_level(
    measured_deg: Optional[float],
    target_deg: Optional[float],
    tolerance_deg: Optional[float],
    dead_zone_deg: Optional[float] = None,
    max_error_deg: Optional[float] = None,
) -> str:
    """ "good" | "near" | "off" for a baseline-relative measurement (see the
    module docstring). Unmeasurable (NaN / missing) is "off", as in scoring."""
    if not (_finite(measured_deg) and _finite(target_deg)):
        return "off"
    good, near = guide_bands(tolerance_deg, dead_zone_deg, max_error_deg)
    err = abs(measured_deg - target_deg)
    if err <= good:
        return "good"
    if err <= near:
        return "near"
    return "off"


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
    measured_deg: Optional[float] = None,
    dead_zone_deg: Optional[float] = None,
    max_error_deg: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Target head line for the lateral neck stretch, in `kps`' pixel space:
    `origin` (shoulder midpoint) → `tip` at the target tilt, `lo`/`hi` at the
    "near" edge and `good_lo`/`good_hi` at the "good" edge (`guide_bands`). With a
    (baseline-relative) `measured_deg` it also grades the pose: `level`,
    signed `error_deg` (measured − target) and `current`, the head line the
    measurement describes (same length as the target line). None when the
    shoulders or the target are missing."""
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
    offset = baseline_deg if _finite(baseline_deg) else 0.0
    base = target_deg + offset
    good, near = guide_bands(tolerance_deg, dead_zone_deg, max_error_deg)

    def point(theta_deg: float) -> list[float]:
        # Inverse of head_lateral_tilt_2d: (lateral, up) = L·(sin θ, cos θ);
        # image dx = lateral · side, dy = −up (image y grows down).
        t = math.radians(theta_deg)
        return [
            float(origin[0] + length * math.sin(t) * side),
            float(origin[1] - length * math.cos(t)),
        ]

    measured = measured_deg if _finite(measured_deg) else None
    return {
        "origin": [float(origin[0]), float(origin[1])],
        "tip": point(base),
        "lo": point(base - near),
        "hi": point(base + near),
        "good_lo": point(base - good),
        "good_hi": point(base + good),
        "current": None if measured is None else point(measured + offset),
        "level": guide_level(
            measured, target_deg, tolerance_deg, dead_zone_deg, max_error_deg
        ),
        "error_deg": None if measured is None else float(measured - target_deg),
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
        g = neck_guide(
            kps,
            scores,
            s.target_deg,
            s.baseline_tilt_deg,
            s.tolerance_deg,
            measured_deg=s.measured_deg,
            dead_zone_deg=s.dead_zone_deg,
            max_error_deg=s.max_error_deg,
        )
        if g is not None:
            names = ("origin", "tip", "lo", "hi", "good_lo", "good_hi")
            pts = _norm_pts(np.array([g[k] for k in names]), size, engine)
            guide = dict(zip(names, pts))
            good, near = guide_bands(s.tolerance_deg, s.dead_zone_deg, s.max_error_deg)
            guide["current"] = (
                None
                if g["current"] is None
                else _norm_pts(np.array([g["current"]]), size, engine)[0]
            )
            guide.update(
                target_deg=_num(s.target_deg, 1),
                tolerance_deg=_num(s.tolerance_deg, 1),
                good_deg=_num(good, 1),
                near_deg=_num(near, 1),
                level=(
                    g["level"] if snapshot.routine.phase in GRADED_PHASES else NEUTRAL
                ),
                error_deg=_num(g["error_deg"], 1),
                in_target=bool(s.in_target),
            )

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
