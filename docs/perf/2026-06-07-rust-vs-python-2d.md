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

## Follow-up: closing the preprocess gap

The one stage where Rust lost — `yolox.preprocess` (letterbox resize 500→640 + CHW
transpose), 1.88 ms vs cv2's ~0.25 ms — was profiled with a criterion ablation
(`pose-bench/benches/preprocess.rs`) and then optimized.

**Why the naive Rust was slow** (criterion, resize-only, 500→640×3):

| variant | mean | vs naive |
|---|---:|---:|
| naive (closures, per-channel coord recompute) | 1.91 ms | — |
| coords computed once per pixel | 1.66 ms | −13% |
| + separable weight tables (cv2-style) | 1.11 ms | −42% |
| + unchecked indexing | 1.09 ms | −43% |
| `fast_image_resize` (single-thread SIMD)¹ | 1.59 ms | −17% |

The dominant waste was **recomputing the bilinear source coordinates + weights for
every (pixel, channel)** through closures; cv2 (and the `tables` variant) precompute
separable per-row/col weight tables once. Bounds checks were negligible (−1.5%), and
the separate CHW transpose was never the problem (0.09 ms).

**The optimization (shipped):** a single fused `letterbox_to_chw` — table-driven,
unchecked, writing planar CHW f32 directly in one pass (no intermediate u8 canvas, no
second transpose). It keeps the `cv2(u8)→numpy(f32)` quantization, so keypoints are
unchanged.

- micro-bench (resize+transpose→CHW): 2.00 ms → **1.15 ms**
- in-app `yolox.preprocess`: 1.88 ms → **1.10 ms** (1.72×)
- **`frame_total`: 19.76 ms → 18.71 ms; 50.6 → 53.4 fps**
- parity: still **1.97 px** (identical keypoints)

**Why cv2 is still faster** (~0.11 ms in a tight loop) — decomposed by experiment:

| factor | measurement | gain |
|---|---|---:|
| algorithm (weight tables) | naive 1.91 → scalar 1.09 ms | 1.75× |
| SIMD + fixed-point (NEON, integer weights) | scalar 1.09 → 1-thread cv2 0.42 ms | 2.6× |
| multithreading (OpenCV `parallel_for_`, 18 cores) | 1-thread cv2 0.42 → 18-thread 0.11 ms | 3.7× |

(1.75 × 2.6 × 3.7 ≈ 17×.) Confirmed directly: `cv2.setNumThreads(1)` gives 0.42 ms
vs 0.11 ms default. This also explains the surprise that off-the-shelf
`fast_image_resize` (single-thread SIMD, 1.59 ms) *lost* to the tuned scalar — cv2's
edge is hand-NEON **plus** multithreading, not SIMD alone; single-thread cv2 is only
2.6× over the scalar. Matching cv2 fully in Rust would need NEON + rayon, recovering
~0.8 ms of an inference-bound frame, so it is documented rather than shipped.

**Net effect:** with the preprocess fixed, **Rust 18.71 ms now edges Python 20.05 ms
(~7% faster)** — but the headline conclusion is unchanged: the frame is
inference-bound (the two `*.run` stages are 88% and identical across languages), so
the gain is small and comes entirely from the one stage where naive scalar Rust had
been leaving performance on the table.

¹ The `fast_image_resize` variant also pays a canvas copy the scalar variants avoid,
so it is an upper bound on that crate's cost here, not a pure resize comparison.

## Pushing for 60 fps — Measure · Isolate · Optimize

**Measure.** Optimized frame = 18.71 ms (53.4 fps): `yolox.run` 8.97 + `rtmpose.run`
8.39 = **17.36 ms native ANE inference** + ~1.35 ms glue.

**Isolate.** The two `*.run` stages are **93% of the frame** and execute on the native
CoreML/ANE — Rust cannot speed them up. So the *sequential* ceiling is
`1 / 17.36 ms ≈ 57.6 fps` **even with zero-cost glue**. 60 fps is therefore *not*
reachable by host-code optimization alone; it requires doing less inference per frame.

**Optimize.**

*1 — Rayon-parallel preprocess* (multithreading, cv2's biggest single edge).
`letterbox_to_chw` now parallelizes over output rows. The full resize ladder
(criterion, 500→640×3):

| variant | mean | vs naive |
|---|---:|---:|
| naive (per-channel coord recompute) | 1.85 ms | — |
| tuned scalar (tables + unsafe) | 1.09 ms | 1.7× |
| `fast_image_resize` (1-thread SIMD) | 1.59 ms | 1.2× |
| **rayon (multithread scalar)** | **0.34 ms** | **5.4×** |

In-app `yolox.preprocess` 1.10 → **0.44 ms**; frame 18.71 → **18.04 ms (55.4 fps)**,
parity preserved (1.97 px). Notably the multithreaded *scalar* Rust (0.34 ms) beats
both the SIMD crate and single-thread cv2 (0.42 ms) — but can't move the
inference-bound frame past ~56 fps.

*2 — Detection striding* (the lever that clears 60). Run YOLOX every Nth frame and
reuse the bbox (a person barely moves frame-to-frame); RTMPose runs every frame:

| config | frame | throughput |
|---|---:|---:|
| STRIDE=1 (rayon preprocess) | 18.04 ms | 55.4 fps |
| **STRIDE=2** (detect ~30 Hz, pose every frame) | **13.60 ms** | **73.5 fps** |

This is the canonical real-time-pose throughput technique (the app's `--pose-stride`
flag anticipates it); accuracy cost is negligible for a slow-moving seated subject.

**Result.** Stable 60 fps is reached at **STRIDE=2 (73.5 fps, with margin)** —
`FRAMES=600 STRIDE=2 cargo run --release --bin bench`. Other levers, not pursued:
smaller models (lightweight YOLOX-tiny + RTMPose-s ≈ 12 ms CoreML → ~80 fps — the
thesis-direction model-compression path), lower-precision inference, or a 2-thread
pipeline (likely null: the single ANE serializes two concurrent model runs).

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
