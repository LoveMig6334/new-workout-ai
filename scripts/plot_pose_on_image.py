"""Run the app's 2D pose stage on a still image and save figures to fig/.

Uses the same `Pose2D` the engine runs (balanced YOLOX-m + RTMPose-m on CoreML)
and the same `engine.overlay.draw_pose_overlay` the dashboard's step-2 panel
uses, so the figure matches what the pipeline sees.

    uv run python scripts/plot_pose_on_image.py <image> [--out-dir fig] [--mirror]

Writes, for an image named <stem>:
    fig/pose_<stem>_overlay.png   frame + COCO-17 rig + shoulder line + tilt ref
    fig/pose_<stem>_panel.png     original | overlay | 2D skeleton plot (dashboard step 3)
    fig/pose_<stem>_keypoints.json  17 keypoints (x, y px) + confidence
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.angles import L_SHOULDER, NOSE, R_SHOULDER, head_lateral_tilt_2d  # noqa: E402
from engine.overlay import SKELETON, draw_pose_overlay  # noqa: E402
from pose2d import Pose2D  # noqa: E402

COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip


def _plot_skeleton(
    ax, kps: np.ndarray, scores: np.ndarray, w: int, h: int, thr: float, mirror: bool
):
    """Dashboard step 3 look: bones from SKELETON, confident joints, shoulder line
    (orange) and mid-shoulder -> nose tilt reference (red), y down."""
    pts = kps.astype(np.float32).copy()
    if mirror:
        pts[:, 0] = w - pts[:, 0]
    vis = scores >= thr
    for a, b in SKELETON:
        if vis[a] and vis[b]:
            ax.plot(pts[[a, b], 0], pts[[a, b], 1], color="#4cc9f0", lw=2.5)
    if vis[NOSE] and vis[L_SHOULDER] and vis[R_SHOULDER]:
        ls, rs, n = pts[L_SHOULDER], pts[R_SHOULDER], pts[NOSE]
        mid = (ls + rs) / 2
        ax.plot([ls[0], rs[0]], [ls[1], rs[1]], color="#ffb347", lw=2.5)
        ax.plot([mid[0], n[0]], [mid[1], n[1]], color="#ff6b6b", lw=2.5)
        ax.scatter([mid[0]], [mid[1]], s=40, color="#ffb347", zorder=3)
    ax.scatter(pts[vis, 0], pts[vis, 1], s=28, color="#2e8b57", zorder=4)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cccccc")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Pose2D on a still image; save figures."
    )
    ap.add_argument("image", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "fig")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument(
        "--mirror", action="store_true", help="selfie view like the dashboard"
    )
    args = ap.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        sys.exit(f"could not read {args.image}")
    h, w = img.shape[:2]

    pose = Pose2D()
    kps, scores = pose.infer(img)

    stem = args.image.stem
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overlay = draw_pose_overlay(
        img, kps, scores, threshold=args.threshold, mirror=args.mirror
    )
    overlay_path = args.out_dir / f"pose_{stem}_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    tilt = float(head_lateral_tilt_2d(kps, scores))
    kp_path = args.out_dir / f"pose_{stem}_keypoints.json"
    kp_path.write_text(
        json.dumps(
            {
                "image": str(args.image),
                "frame_wh": [w, h],
                "model": "rtmlib balanced (YOLOX-m + RTMPose-m), CoreML",
                "head_lateral_tilt_2d_deg": None if np.isnan(tilt) else round(tilt, 2),
                "keypoints": [
                    {
                        "name": n,
                        "x": round(float(x), 1),
                        "y": round(float(y), 1),
                        "score": round(float(s), 3),
                    }
                    for n, (x, y), s in zip(COCO_NAMES, kps, scores)
                ],
            },
            indent=2,
        )
    )

    show = (lambda a: a[:, ::-1]) if args.mirror else (lambda a: a)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5 * h / w + 0.6), dpi=150)
    axes[0].imshow(cv2.cvtColor(show(img), cv2.COLOR_BGR2RGB))
    axes[0].set_title("1 · Input frame")
    axes[1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    tilt_txt = "n/a" if np.isnan(tilt) else f"{tilt:+.1f}°"
    axes[1].set_title("2 · RTMPose-m COCO-17 overlay")
    _plot_skeleton(axes[2], kps, scores, w, h, args.threshold, args.mirror)
    axes[2].set_title(f"3 · 2D skeleton (head tilt {tilt_txt})")
    for ax in axes[:2]:
        ax.axis("off")
    fig.tight_layout()
    panel_path = args.out_dir / f"pose_{stem}_panel.png"
    fig.savefig(panel_path, bbox_inches="tight")

    print(f"head_lateral_tilt_2d = {tilt_txt}")
    for n, s in zip(COCO_NAMES, scores):
        print(f"  {n:15s} {s:.3f}")
    for p in (overlay_path, panel_path, kp_path):
        print(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")


if __name__ == "__main__":
    main()
