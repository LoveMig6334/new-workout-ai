"""Benchmark VoxCPM2 (MLX) on the demo's actual Thai coaching phrases.

Reports steady-state RTF (after a warmup call, so MLX kernel compilation is
excluded) plus time-to-first-audio, which is what the live-nudge path actually
feels. Run:

    uv run python scripts/bench_voxcpm.py
    uv run python scripts/bench_voxcpm.py --model models/voxcpm2/bf16 --timesteps 5 7 10
"""

from __future__ import annotations

import argparse
import statistics
import time

# The phrases the routine actually speaks: fixed cues (precached at startup)
# and representative live LLM nudges (synthesized on the fly).
CUE_PHRASES = [
    "เอียงหัวไปทางซ้าย",
    "เอียงหัวไปทางขวา",
    "สาม",
    "สอง",
    "หนึ่ง",
    "เริ่ม",
    "พักได้",
]
NUDGE_PHRASES = [
    "ท่าใช้ได้เลย ขยับทางซ้ายอีกนิดนึง",
    "เอียงหัวลงอีกหน่อย ค่อยๆ นะครับ",
    "ไหล่ขวายกสูงไป ผ่อนไหล่ลงนิดนึง",
    "ดีมากครับ ค้างไว้แบบนี้",
]


def bench(model, text: str, timesteps: int) -> tuple[float, float, float]:
    """Return (wall_s, audio_s, ttfa_s) for one synthesis.

    `seg.audio_samples` is a dict ({'samples': int, ...}) and `seg.audio_duration`
    is a display string, so sample count is the only reliable length source.
    """
    t0 = time.perf_counter()
    ttfa = None
    total_samples = 0
    sr = 48000
    for seg in model.generate(text=text, inference_timesteps=timesteps, cfg_value=2.0):
        if ttfa is None:
            ttfa = time.perf_counter() - t0
        total_samples += int(seg.audio_samples["samples"])
        sr = int(seg.sample_rate)
    wall = time.perf_counter() - t0
    return wall, total_samples / sr, (ttfa if ttfa is not None else wall)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/voxcpm2/8bit")
    ap.add_argument("--timesteps", type=int, nargs="+", default=[5, 7, 10])
    args = ap.parse_args()

    from mlx_audio.tts.utils import load_model

    t0 = time.perf_counter()
    model = load_model(args.model)
    load_s = time.perf_counter() - t0
    print(f"model: {args.model}   load: {load_s:.2f}s\n")

    # Warm up MLX kernel compilation so it does not pollute the first sample.
    bench(model, "ทดสอบ", args.timesteps[0])

    for ts in args.timesteps:
        print(f"--- inference_timesteps={ts} ---")
        for label, phrases in (("cue", CUE_PHRASES), ("nudge", NUDGE_PHRASES)):
            speeds, walls, ttfas = [], [], []
            for text in phrases:
                wall, audio_s, ttfa = bench(model, text, ts)
                speeds.append(audio_s / wall)  # x-realtime; higher is faster
                walls.append(wall)
                ttfas.append(ttfa)
            print(
                f"  {label:5s} n={len(phrases)}  "
                f"{statistics.median(speeds):.2f}x realtime "
                f"(min {min(speeds):.2f} max {max(speeds):.2f})  "
                f"wall {statistics.median(walls):.2f}s  "
                f"ttfa {statistics.median(ttfas):.2f}s"
            )
        print()

    print("Above 1.0x means synthesis outpaces playback (faster than real time).")


if __name__ == "__main__":
    main()
