"""Decode the fixture once (cv2, BGR) to a raw buffer both Python and Rust read,
and capture Pose2D's keypoints/scores as the cross-language parity reference.

Run: uv run python scripts/export_fixture_and_reference.py
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

FIXTURE = PROJECT_ROOT / "data" / "neck_stretch" / "neck_stretch_01.jpg"
BIN = PROJECT_ROOT / "data" / "neck_stretch_01_bgr.bin"
META = PROJECT_ROOT / "data" / "neck_stretch_01_meta.json"
REF = PROJECT_ROOT / "data" / "neck_stretch_01_pose_ref.json"


def main() -> None:
    assert FIXTURE.exists(), f"missing fixture: {FIXTURE}"
    img = cv2.imread(str(FIXTURE), cv2.IMREAD_COLOR)  # BGR, HxWx3 uint8
    assert img is not None and img.dtype == np.uint8 and img.ndim == 3
    h, w = img.shape[:2]

    # Raw BGR buffer: row-major H, W, 3 (B,G,R per pixel) — what cv2 holds.
    BIN.write_bytes(np.ascontiguousarray(img).tobytes())
    META.write_text(json.dumps({"h": int(h), "w": int(w)}))
    print(f"[export] wrote {BIN.name} ({h}x{w}x3) + {META.name}")

    from pose2d import Pose2D

    pose = Pose2D(mode="balanced", accelerator="coreml")
    kps, scores = pose.infer(img)  # (17,2), (17,)
    REF.write_text(
        json.dumps(
            {
                "h": int(h),
                "w": int(w),
                "keypoints": kps.astype(float).tolist(),
                "scores": scores.astype(float).tolist(),
            }
        )
    )
    print(
        f"[export] wrote {REF.name}: kps[0]={kps[0].tolist()} score[0]={scores[0]:.3f}"
    )


if __name__ == "__main__":
    main()
