"""Python 8-stage breakdown of the 2D pose pipeline (balanced + CoreML), matching
the Rust pose-bench schema. Drives rtmlib's sub-methods directly so preprocess /
native run / postprocess are isolated. Reads the same byte-identical fixture .bin.

Run: uv run python scripts/profile_pose2d_breakdown.py --frames 600 --warmup 30
"""

from __future__ import annotations
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

BIN = PROJECT_ROOT / "data" / "neck_stretch_01_bgr.bin"
META = PROJECT_ROOT / "data" / "neck_stretch_01_meta.json"

STAGES = [
    "yolox.preprocess",
    "yolox.run",
    "yolox.postprocess",
    "rtmpose.preprocess",
    "rtmpose.run",
    "rtmpose.postprocess",
    "angles",
    "frame_total",
]


def p95(vals: list[float]) -> float:
    s = sorted(vals)
    return s[int(0.95 * (len(s) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--accelerator", choices=["cpu", "coreml"], default="coreml")
    args = ap.parse_args()

    meta = json.loads(META.read_text())
    h, w = meta["h"], meta["w"]
    img = np.frombuffer(BIN.read_bytes(), dtype=np.uint8).reshape(h, w, 3).copy()  # BGR

    from analysis.angles import head_lateral_tilt_2d
    from pose2d import Pose2D
    from pose3d import coco17_to_h36m17

    pose = Pose2D(mode="balanced", accelerator=args.accelerator)
    det = pose._body.det_model
    posem = pose._body.pose_model

    samples: dict[str, list[float]] = {k: [] for k in STAGES}

    def run_frame(record: bool) -> None:
        f0 = time.perf_counter()

        s = time.perf_counter()
        padded, ratio = det.preprocess(img)
        if record:
            samples["yolox.preprocess"].append(time.perf_counter() - s)

        s = time.perf_counter()
        det_out = det.inference(padded)  # native session.run
        if record:
            samples["yolox.run"].append(time.perf_counter() - s)

        s = time.perf_counter()
        boxes = det.postprocess(det_out[0], ratio)
        if record:
            samples["yolox.postprocess"].append(time.perf_counter() - s)

        bbox = boxes[0] if len(boxes) else [0, 0, w, h]

        s = time.perf_counter()
        resized, center, scale = posem.preprocess(img, bbox)
        if record:
            samples["rtmpose.preprocess"].append(time.perf_counter() - s)

        s = time.perf_counter()
        pose_out = posem.inference(resized)  # native session.run
        if record:
            samples["rtmpose.run"].append(time.perf_counter() - s)

        s = time.perf_counter()
        kpts, scores = posem.postprocess(pose_out, center, scale)
        if record:
            samples["rtmpose.postprocess"].append(time.perf_counter() - s)

        s = time.perf_counter()
        _ = coco17_to_h36m17(kpts[0], scores[0])
        _ = head_lateral_tilt_2d(kpts[0], scores[0])
        if record:
            samples["angles"].append(time.perf_counter() - s)

        if record:
            samples["frame_total"].append(time.perf_counter() - f0)

    print(f"[breakdown] platform {platform.platform()}")
    print(f"[breakdown] warmup {args.warmup} ...")
    for _ in range(args.warmup):
        run_frame(False)
    print(f"[breakdown] measuring {args.frames} ...")
    wall0 = time.time()
    for _ in range(args.frames):
        run_frame(True)
    wall = time.time() - wall0
    fps = args.frames / wall

    print(f"\n=== Python Pose2D breakdown (balanced + {args.accelerator}) ===")
    print(f"{'stage':<22} {'mean ms':>9} {'p95 ms':>9}")
    print("-" * 44)
    md = [
        f"## python ({args.accelerator})\n",
        f"- Frames: **{args.frames}** (warmup {args.warmup}) · wall **{wall:.2f}s** · **{fps:.1f} fps**\n",
        "| stage | mean ms | p95 ms |\n|---|---:|---:|",
    ]
    for st in STAGES:
        v = samples[st]
        if not v:
            continue
        mean_ms = statistics.mean(v) * 1000
        p95_ms = p95(v) * 1000
        print(f"{st:<22} {mean_ms:>9.3f} {p95_ms:>9.3f}")
        md.append(f"| {st} | {mean_ms:.3f} | {p95_ms:.3f} |")
    print(f"\nwall {wall:.2f}s  throughput {fps:.1f} fps")

    if args.output:
        Path(args.output).write_text("\n".join(md) + "\n")
        print(f"[breakdown] wrote {args.output}")


if __name__ == "__main__":
    main()
