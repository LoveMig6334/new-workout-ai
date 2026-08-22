"""Correctness gate: compare Rust keypoints against the Python Pose2D reference.
Asserts <=3 px position error and <=0.05 score error on joints the reference
considers visible (score >= 0.3). A clean run agrees to <2px; the 3px band proves
the port matches Python while absorbing CoreML/ANE cross-runtime float jitter so
the gate does not flake on re-runs.

Run: uv run python scripts/compare_pose_parity.py /Users/thatt/Dev/rust_project/pose-bench/out/rust_pose.json
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF = PROJECT_ROOT / "data" / "neck_stretch_01_pose_ref.json"

PX_TOL = 3.0
SCORE_TOL = 0.05


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: compare_pose_parity.py <rust_pose.json>")
        return 2
    ref = json.loads(REF.read_text())
    rust = json.loads(Path(sys.argv[1]).read_text())

    rk = np.array(ref["keypoints"], dtype=float)
    rs = np.array(ref["scores"], dtype=float)
    uk = np.array(rust["keypoints"], dtype=float)
    us = np.array(rust["scores"], dtype=float)

    assert rk.shape == uk.shape == (17, 2), f"bad shapes {rk.shape} {uk.shape}"

    visible = rs >= 0.3
    px_err = np.linalg.norm(rk - uk, axis=1)
    score_err = np.abs(rs - us)

    max_px = float(px_err[visible].max()) if visible.any() else 0.0
    max_score = float(score_err.max())

    print(f"visible joints: {int(visible.sum())}/17")
    print(f"max px error (visible):  {max_px:.3f}  (tol {PX_TOL})")
    print(f"max score error:         {max_score:.3f}  (tol {SCORE_TOL})")
    worst = int(np.argmax(np.where(visible, px_err, -1)))
    print(f"worst joint {worst}: ref={rk[worst].tolist()} rust={uk[worst].tolist()}")

    ok = max_px <= PX_TOL and max_score <= SCORE_TOL
    print("PARITY: PASS" if ok else "PARITY: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
