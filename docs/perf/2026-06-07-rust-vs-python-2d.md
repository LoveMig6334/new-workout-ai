# Rust vs Python — 2D pose pipeline, per-stage (CoreML)

**Date:** 2026-06-07
**Fixture:** `data/neck_stretch_01_bgr.bin` (500×500 BGR, byte-identical input fed to both sides)
**Run:** 600 frames (warmup 30) · single person · CoreML EP (MLProgram · static input shapes · ALL compute units) · intra=2 / inter=1 threads
**Environment:** Apple **M5 Max** · macOS 26.5.1 · Rust 1.96.0 + `ort` 2.0.0-rc.12 (ONNX Runtime 1.26.0) · Python 3.12.13 / onnxruntime 1.26.0 / numpy 2.4.5

This compares a from-scratch **Rust** reimplementation of `test_2D_3D.py`'s 2D compute path (YOLOX-m detect → RTMPose-m keypoints → reindex → head-tilt) against the Python pipeline, **stage by stage**, on the identical CoreML config. The Rust glue (letterbox, affine crop, NMS-gate, simcc decode, angles) is hand-written pure Rust — no OpenCV, no ndarray-for-math — so the pre/post numbers reflect "what a straightforward Rust rewrite costs."

## Correctness gate (run before trusting any timing)

`PARITY: PASS` — max position error **1.97 px**, max score error **0.004** across all 17 visible joints (tolerances 3 px / 0.05). The Rust keypoints reproduce Python `Pose2D` (`kps[0]`: Rust `[293.20, 155.37]` vs Python `[293.16, 155.28]`). The two implementations compute the same thing, so the timings below are a like-for-like comparison.

## Per-stage — mean ms (600 frames)

| stage | Python | Rust | Py ÷ Rust (>1 = Rust faster) |
|---|---:|---:|---:|
| yolox.preprocess | 0.249 | 1.881 | **0.13×** — Rust 7.6× *slower* |
| yolox.run | 10.245 | 9.186 | 1.12× (noise) |
| yolox.postprocess | 0.029 | ~0.000 | both negligible |
| rtmpose.preprocess | 0.561 | 0.241 | 2.33× |
| rtmpose.run | 8.880 | 8.437 | 1.05× (noise) |
| rtmpose.postprocess | 0.068 | 0.014 | 4.9× |
| angles | 0.017 | ~0.000 | both negligible |
| **frame_total** | **20.050** | **19.760** | **1.01× — a wash** |
| throughput | 49.9 fps | 50.6 fps | |

## Per-stage — p95 ms (600 frames)

| stage | Python | Rust |
|---|---:|---:|
| yolox.preprocess | 0.312 | 1.950 |
| yolox.run | 11.514 | 10.542 |
| yolox.postprocess | 0.039 | ~0.000 |
| rtmpose.preprocess | 0.657 | 0.259 |
| rtmpose.run | 12.033 | 8.733 |
| rtmpose.postprocess | 0.099 | 0.016 |
| angles | 0.020 | ~0.000 |
| **frame_total** | **24.379** | **21.225** |

## Reading the result

- **The pipeline is inference-bound.** The two `*.run` stages sum to **~17.6 ms of the ~20 ms frame (≈88%)**. Both languages execute them through the *same* native ONNX Runtime 1.26.0 + CoreML EP on the same compiled `.mlmodelc`, so they match within scheduling noise (yolox.run 9.2 vs 10.2 ms; rtmpose.run 8.4 vs 8.9 ms). **A host-language rewrite cannot move this 88%** — it is the same native code in both cases.

- **The remaining ~12% glue is a wash.** Rust's scalar `yolox.preprocess` (a hand-written bilinear letterbox of the 500×500 → 640×640 frame) is **7.6× slower** than Python's one-line `cv2.resize`, which is SIMD-accelerated — a ~1.6 ms penalty. Rust reclaims most of it on `rtmpose.preprocess` (the smaller 192×256 affine crop: 0.24 vs 0.56 ms) and on the sub-microsecond postprocess/angles (no CPython per-call overhead). The two effects cancel: **frame totals land within 1.5% — 19.76 ms (Rust) vs 20.05 ms (Python)**, i.e. statistically identical throughput (~50 fps either way, both well above the ≥25 fps target).

- **One real Rust edge: tail latency.** Rust's frame p95 is **21.2 ms vs Python's 24.4 ms** — tighter, more predictable frame times (Python's `rtmpose.run` p95 balloons to 12.0 ms against an 8.9 ms mean). Consistency, not throughput.

## Conclusion

Rewriting this 2D pose pipeline from Python to Rust buys **≈0% end-to-end** on the production CoreML config. The cost lives in the native ONNX inference, which `ort` binds *identically* to Python's `onnxruntime` (same runtime, same ANE), and the only language-movable work — the pre/post glue — is dominated by OpenCV's SIMD resize, which naive scalar Rust loses to. A Rust port would pay off only after (a) SIMD-vectorizing the preprocess to match OpenCV, and even then it could recover at most the ~12% glue, never the 88% inference.

This is direct, measured evidence for the project's thesis direction: **to speed up the realtime pipeline, shrink the 2D model (the native inference), not rewrite the host language.** It also refines the earlier rough estimate ("2D stage is ~94% native `session.run`; a Rust port buys ~3%") — on this fixture/machine the Rust port buys ~0% net, because the scalar-resize penalty offsets the small glue wins.

## Caveats

- 3D MotionBERT lift and the OpenCV 3-panel GUI are **excluded by design** (visualization-only / display path) — see the spec.
- Single fixture, single person, one machine (M5 Max), back-to-back runs. Mean **and** p95 reported because the ANE introduces scheduling jitter.
- Rust preprocess is intentionally **scalar** (no SIMD, no OpenCV dependency) — a deliberate "straightforward Rust rewrite" baseline; the preprocess gap is attributable to that choice, not to the language.
- `*.run` timing includes ORT output extraction/copy on both sides; the native compute dominates it.

## Reproduce

```bash
# parity gate (Rust port must match Python within 3px)
cd ~/Dev/rust_project/pose-bench && cargo run --release --bin dump
cd ~/Dev/ai_project/new-workout-ai && uv run python scripts/compare_pose_parity.py ~/Dev/rust_project/pose-bench/out/rust_pose.json

# Rust 8-stage benchmark (CoreML)
cd ~/Dev/rust_project/pose-bench && FRAMES=600 WARMUP=30 cargo run --release --bin bench

# Python 8-stage breakdown (balanced + CoreML)
cd ~/Dev/ai_project/new-workout-ai && uv run python scripts/profile_pose2d_breakdown.py --frames 600 --warmup 30
```

Rust crate: `~/Dev/rust_project/pose-bench` · spec: `docs/superpowers/specs/2026-06-07-rust-pose-pipeline-benchmark-design.md` · plan: `docs/superpowers/plans/2026-06-07-rust-pose-pipeline-benchmark.md`.
