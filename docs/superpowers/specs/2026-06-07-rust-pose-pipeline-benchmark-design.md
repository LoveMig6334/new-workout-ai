# Rust Port + Benchmark of the 2D Pose Pipeline — Design Spec

**Date:** 2026-06-07
**Status:** Draft — awaiting user review

## 1. Purpose

Reimplement the per-frame **compute** of `src/test_2D_3D.py`'s 2D path in Rust, and
produce a **stage-by-stage** speed comparison against the current Python pipeline under
an identical CoreML execution config. The deliverable is evidence: a per-part table that
shows exactly where a native (Rust) rewrite does and does not help.

This is a measurement project, not a product rewrite. It directly informs the
[`rtmpose-compression`](2026-05-27-rtmpose-compression-design.md) thesis direction —
"compress the model, not rewrite the host" — by quantifying the host-rewrite ceiling.

The pipeline ported, per frame:

```
fixture frame (BGR)
  → YOLOX-m  : letterbox → session.run → grid-decode + NMS  → top person bbox
  → RTMPose-m: affine crop (192×256) + normalize → session.run → simcc arg-max decode → (17,2) kps + (17,) scores
  → coco17_to_h36m17 reindex
  → 2D angle cookbook (head_lateral_tilt_2d, CVA, fwd-head, neck-flex, shoulder-asym)
```

## 2. Scope

### In scope
- Rust reimplementation of YOLOX-m detection + RTMPose-m keypoints via the `ort` crate
  (ONNX Runtime) with the **CoreML execution provider** (Apple Neural Engine).
- Rust port of the COCO→H36M reindex and the pure-function 2D angle cookbook.
- A headless Rust benchmark binary: static-fixture loop, warmup, per-stage timing,
  markdown output.
- A matching Python per-stage breakdown harness (`scripts/profile_pose2d_breakdown.py`).
- A correctness gate comparing Rust keypoints/scores against Python on the same fixture.
- A comparison writeup with the per-stage numbers and the conclusion.

### Non-goals (explicitly excluded)
- **3D MotionBERT lift** — it is a PyTorch `.bin` (DSTformer), visualization-only, and
  out of the measurement path. Excluded entirely.
- **OpenCV 3-panel visualization / `imshow` / window** — display path, host-dependent,
  not the compute being measured. Headless only (mirrors `profile_pipeline.py`, which
  deliberately omits `imshow`).
- **Live camera capture** — the benchmark drives a static fixture for determinism and
  reproducibility. No `WebcamCapture` equivalent in Rust.
- **Training / compression / model export.**
- No changes to the Python app's runtime behavior. The only Python addition is the new
  profiling script.

## 3. Background: why this benchmark is honest about its ceiling

The heavy cost of the 2D path is two `session.run()` calls (YOLOX-m + RTMPose-m).
Those run inside the **native ONNX Runtime C++ library** on the **CoreML EP**
(balanced is 8.7 fps on CPU vs 54 fps on CoreML — see
`docs/perf/2026-05-23-coreml-experiment.md`).

Rust's `ort` crate (v2.0.0-rc.12) is a thin wrapper over the **same native ONNX Runtime**
and registers the **same CoreML EP**. Therefore the two `session.run` stages are expected
to take **essentially identical wall-clock time in Python and Rust by construction** — a
language rewrite cannot speed up work done by a shared native library on the ANE.

What Rust *can* improve is the glue currently done in numpy/cv2 + the Python interpreter:
YOLOX letterbox + grid-decode + NMS; RTMPose affine warp + mean/std normalize + simcc
arg-max decode; the reindex; the angle math — plus per-call FFI/interpreter overhead. A
prior rough measurement put that glue at **~6% of the 2D stage → ~3% per frame**. This
spec's benchmark exists to **measure that number per stage**, precisely, rather than
assert it.

Success = a correct port + a clean per-stage comparison. Success is **not** "Rust is
multiples faster"; the expected and acceptable result is parity on `*.run` and a modest
glue win.

## 4. Approach decision: pure-Rust dependencies

Two ways to handle the cv2/numpy glue in Rust:

- **(Chosen) Pure-Rust deps** — `ort` + `ndarray` + `fast_image_resize` (letterbox) + a
  hand-written affine warp / NMS / simcc-decode. No system OpenCV. This is the honest
  measurement of what a Rust rewrite costs, and it keeps the glue timing attributable to
  Rust rather than to a re-linked C++ OpenCV. Numeric parity to Python is validated within
  a few-pixel tolerance (§8), not required to be bit-exact.
- **(Rejected) `opencv` crate** — pixel-identical preprocessing, but pulls in the full
  OpenCV system library and makes the glue timing partly re-measure the same C++ OpenCV,
  muddying the "Rust glue is faster" claim.

## 5. Architecture

### 5.1 Project layout

New crate, separate from the existing `rust-starter`:

```
~/Dev/rust_project/pose-bench/
├── Cargo.toml
├── models/                       # copied so the crate is self-contained
│   ├── yolox_m_8xb8-300e_humanart-c2c7a14a.onnx
│   └── rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx
├── data/
│   └── neck_stretch_01.jpg       # copied from the main repo (same fixture as Python)
├── src/
│   ├── lib.rs                    # re-exports modules; keeps logic importable + testable
│   ├── session.rs                # ort Session construction (CoreML EP, threads)
│   ├── coco.rs                   # COCO-17 index constants + skeleton
│   ├── yolox.rs                  # preprocess / infer / postprocess (detection)
│   ├── rtmpose.rs                # preprocess / infer / postprocess (keypoints)
│   ├── angles.rs                 # 2D cookbook + coco17→h36m17 reindex
│   ├── pipeline.rs               # one-frame glue: frame → (kps, scores, angles)
│   ├── timing.rs                 # Instant-based stage timer + mean/p95 stats
│   └── bin/
│       ├── bench.rs              # the benchmark harness (main deliverable)
│       └── dump.rs               # dump kps/scores JSON for the correctness gate
└── docs/                         # optional local notes
```

### 5.2 Module responsibilities

Each module mirrors a Python counterpart so behavior is auditable side-by-side.

- **`session.rs`** — builds an `ort::session::Session` per ONNX model with the CoreML EP
  and the thread pinning that matches `src/pose2d.py` (§6). One function:
  `build_session(model_path, accelerator) -> Session`.
- **`coco.rs`** — the COCO-17 index constants (`NOSE`, `L_SHOULDER`, …) and the skeleton
  bone list. Mirrors the constants in `analysis/angles.py`.
- **`yolox.rs`** — port of `rtmlib/tools/object_detection/yolox.py`:
  - `preprocess(img) -> (letterboxed CHW f32 tensor, ratio)` — resize so the long side
    fits 640, pad to 640×640 with value 114, **no mean/std** (YOLOX humanart ONNX takes
    raw 0–255). Bilinear via `fast_image_resize` (≈ `cv2.INTER_LINEAR`).
  - `infer(session, tensor) -> raw output`.
  - `postprocess(output, ratio, score_thr=0.7, nms_thr=0.45) -> Vec<bbox>` — grid decode
    over strides {8,16,32}, `(xy+grid)*stride`, `exp(wh)*stride`, xywh→xyxy, `/ratio`,
    multiclass NMS, `human` mode (person class only). Returns boxes; caller takes the top.
- **`rtmpose.rs`** — port of `rtmlib/tools/pose_estimation/rtmpose.py` + `pre/post`:
  - `preprocess(img, bbox) -> (CHW f32 tensor, center, scale)` — `bbox_xyxy2cs` with
    padding 1.25, `top_down_affine` to 192×256 (affine warp, bilinear sampler), then
    `(px - mean)/std` with mean `(123.675,116.28,103.53)` / std `(58.395,57.12,57.375)`.
  - `infer(session, tensor) -> [simcc_x, simcc_y]`.
  - `postprocess(simcc_x, simcc_y, center, scale) -> (kps (17,2), scores (17,))` —
    `get_simcc_maximum` (arg-max over bins, value→score, negative-max ⇒ coord −1), divide
    by `simcc_split_ratio=2.0`, rescale `kps/input_size*scale + center − scale/2`.
- **`angles.rs`** — `coco17_to_h36m17` reindex + the pure 2D functions
  (`head_lateral_tilt_2d`, `craniovertebral_angle_2d`, `forward_head_offset_normalized_2d`,
  `neck_flexion_2d`, `shoulder_elevation_asymmetry_2d`), each NaN-gated at score 0.3,
  ported faithfully from `analysis/angles.py`. These are cheap; included so the comparison
  covers the whole measurement path.
- **`pipeline.rs`** — `infer_frame(yolox, rtmpose, img) -> FrameResult` runs the full
  chain and returns keypoints + scores + the angle dict. Single inference of the
  highest-score person (matches `Pose2D.infer`).
- **`timing.rs`** — a stage timer (label → `Vec<Duration>`) and mean/p95 reduction; the
  p95 index formula matches `profile_pipeline.py` (`sorted[int(0.95*(n-1))]`).

## 6. CoreML parity

The Rust Session must reproduce `src/pose2d.py`'s provider config so the comparison is
fair and so YOLOX does not hit the dynamic-shape zero-detection crash:

| Python (`_COREML_PROVIDER`)        | Rust `ort` CoreML EP (intent)                         |
|------------------------------------|-------------------------------------------------------|
| `ModelFormat=MLProgram`            | model format → MLProgram                              |
| `RequireStaticInputShapes=1`       | static input shapes → true (keeps YOLOX NMS subgraph on CPU) |
| `MLComputeUnits=ALL`               | compute units → All (CPU+GPU+ANE)                    |
| `ModelCacheDirectory=models/coreml_cache` | model cache dir → crate-local cache            |
| `SpecializationStrategy=FastPrediction` | specialization strategy → FastPrediction        |
| `intra_op_num_threads=2`, `inter_op=1` | `with_intra_threads(2)`, `with_inter_threads(1)` |
| providers `[CoreML, CPU]`          | EP list `[CoreML, CPU]` (CPU fallback)               |

Implementation note: these map to the `ort` `ep::CoreML` builder where typed setters
exist; any option lacking a typed setter is applied via `ort`'s raw provider-option
key/value API (the same string keys ONNX Runtime uses). The exact builder method names are
pinned during implementation by reading the resolved `ort` 2.0.0-rc.12 source / `cargo
doc` — **not** guessed. The CoreML model cache is pre-warmed once before timing so first-
inference compilation cost is excluded.

A `--cpu` flag on the bench binary swaps to the CPU EP (2 threads) for an optional
secondary run; the headline comparison is CoreML-vs-CoreML.

## 7. Benchmark harnesses (identical schema both languages)

Both harnesses load the **same fixture** (`data/neck_stretch_01.jpg`), warm up `W` frames,
then time `N` frames, recording these stages and reporting mean + p95 (ms):

```
yolox.preprocess
yolox.run            (native session.run)
yolox.postprocess    (grid decode + NMS)
rtmpose.preprocess
rtmpose.run          (native session.run)
rtmpose.postprocess  (simcc decode + rescale)
angles+reindex
frame_total
```

Defaults: `W=30`, `N=600` (overridable by flag), matching `profile_pipeline.py`.

### 7.1 Rust — `src/bin/bench.rs`
Loads models + fixture, builds CoreML sessions, warms up, runs the loop timing each
sub-stage with `std::time::Instant`, prints a console table and appends a markdown block
(label, machine, ort/onnxruntime version, mean/p95 per stage, fps).

### 7.2 Python — `scripts/profile_pose2d_breakdown.py` (new, in the main repo)
Drives `rtmlib`'s sub-methods directly so the same stages are isolated:
`det_model.preprocess / det_model.inference / det_model.postprocess` and the RTMPose
equivalents, under the app's real **balanced + CoreML** `Pose2D` config. Same fixture,
same `W`/`N`, same markdown schema and p95 formula. This is necessary because the existing
`profile_pipeline.py` times `pose2d.infer` as a single black box and uses the
`lightweight + CPU` model — neither lets us compare per part against the Rust port.

## 8. Correctness gate (run before trusting any timing)

A wrong port makes timings meaningless, so parity is verified first:

1. Python: dump `Pose2D(mode="balanced", accelerator="coreml").infer(fixture)` →
   `kps (17,2)`, `scores (17,)` to JSON.
2. Rust (`src/bin/dump.rs`): run the same fixture through the ported pipeline → JSON.
3. A small comparison (script or test) asserts, on joints with Python score ≥ 0.3:
   - max per-keypoint pixel error ≤ ~2 px, and
   - max per-keypoint score delta ≤ ~0.05.

Tolerances are non-zero by design (pure-Rust resize/affine differ slightly from cv2 at the
sub-pixel level). Divergence beyond tolerance is a port bug to fix before benchmarking. The
parity result is recorded in the comparison doc.

## 9. Methodology controls

- Same machine, runs back-to-back; nothing else heavy running.
- Same fixture, same `W`/`N`, single person (top detection only).
- CoreML model cache pre-warmed on both sides; warmup frames excluded from stats.
- Record: machine (chip), macOS version, `onnxruntime` version (Python), `ort` +
  bundled ONNX Runtime version (Rust), Python/numpy versions.
- Report mean **and** p95 (ANE has async/scheduling tails; mean alone hides them).
- Caveat noted in the writeup: identical EP ⇒ `*.run` parity is expected, not a finding.

## 10. Deliverables

1. `~/Dev/rust_project/pose-bench/` — the crate (pipeline + `bench` + `dump` binaries).
2. `scripts/profile_pose2d_breakdown.py` — the Python per-stage breakdown harness.
3. `docs/perf/2026-06-07-rust-vs-python-2d.md` — comparison writeup: per-stage mean/p95
   for Python and Rust side by side, the ratio per stage, the correctness-parity result,
   environment block, and the conclusion (where Rust helps, by how much, and what that
   implies for the host-rewrite-vs-model-compression question).

## 11. Risks & mitigations

- **`ort` CoreML option coverage** — a typed setter may be missing for one of the Python
  options. *Mitigation:* `ort`'s raw provider-option API accepts the same string keys ONNX
  Runtime uses; fall back to that. Verify EP actually registered via `is_available()` +
  log the active providers.
- **YOLOX dynamic-shape crash on CoreML** — same failure mode Python hit. *Mitigation:*
  `RequireStaticInputShapes` parity (§6); CPU EP fallback in the provider list.
- **Preprocessing numeric drift** — pure-Rust resize/affine vs cv2. *Mitigation:* the §8
  tolerance gate; if a joint exceeds tolerance, match cv2's interpolation more closely
  (e.g. align bilinear sample coordinates / border handling) before considering opencv.
- **ANE timing variance** — *Mitigation:* p95 reporting, adequate `N`, pre-warm, quiet
  machine.
- **rtmlib version drift** — the Python breakdown calls rtmlib sub-methods directly; if
  rtmlib's API shifts the harness breaks loudly (not silently). Pinned by the lockfile.

## 12. Out-of-scope follow-ups (noted, not done here)
- Exporting MotionBERT to ONNX to benchmark the 3D lift cross-backend.
- A live-camera Rust path / GUI.
- Wiring the Rust pipeline into the streaming-server direction.
