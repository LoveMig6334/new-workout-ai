# Rust Pose Pipeline Benchmark — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reimplement `src/test_2D_3D.py`'s 2D compute path (YOLOX-m detect → RTMPose-m keypoints → COCO→H36M reindex → head-tilt angle) in Rust using the `ort` crate with the CoreML EP, and produce a stage-by-stage speed comparison against the Python pipeline under an identical CoreML config.

**Architecture:** A standalone Rust crate (`~/Dev/rust_project/pose-bench`) ports the per-frame compute with pure-Rust glue (hand-written letterbox / affine warp / simcc decode — no system OpenCV). A correctness gate compares Rust keypoints against a Python reference (≤2 px / ≤0.05 score) before any timing is trusted. Two harnesses (Rust `bench` binary + a new Python `profile_pose2d_breakdown.py`) emit the same 8-stage timing schema on a byte-identical pre-decoded fixture, and a writeup tabulates the per-stage comparison.

**Tech Stack:** Rust 1.96, `ort` 2.0.0-rc.12 (ONNX Runtime + CoreML EP), `serde`/`serde_json`, `anyhow`. Python side: existing `uv` project, `rtmlib`, `onnxruntime` 1.26, `Pose2D`.

**Key facts established during design (do not re-derive):**
- **YOLOX-m ONNX has NMS baked in.** Input `input:(1,3,640,640) f32`. Outputs `dets:(1,N,5)` = `[x1,y1,x2,y2,score]` and `labels:(1,N) i64`. So postprocess is just: divide boxes by the letterbox ratio and keep `score > 0.3` (the rtmlib "nms-in-model" branch). No grid decode, no manual NMS. The dynamic `N` is exactly why CoreML needs `RequireStaticInputShapes`.
- **RTMPose-m ONNX.** Input `input:(1,3,256,192) f32` (H=256, W=192). Outputs `simcc_x:(1,17,384)`, `simcc_y:(1,17,512)`.
- **rtmlib feeds BGR to both models** (cv2 channel order, no RGB swap) and applies RTMPose mean `(123.675,116.28,103.53)` / std `(58.395,57.12,57.375)` in **BGR-channel order** (mean[0] subtracted from the B channel). The Rust port MUST replicate this exactly or keypoints won't match the Python reference.
- **`top_down_affine` with `rot=0` reduces to a uniform scale+translate.** With `s = 192/scale0` (scale0 = aspect-fixed bbox width) and bbox `center=(cx,cy)`, output pixel `(ox,oy)` in 192×256 samples source at `src_x = cx + (ox-96)/s`, `src_y = cy + (oy-128)/s`, bilinear, border value 0. (Derivation: the 3-point correspondence collapses to center→(96,128), uniform scale s.)
- **`get_simcc_maximum`:** per keypoint, `x_loc=argmax(simcc_x[k])`, `y_loc=argmax(simcc_y[k])`, `val=0.5*(max_x+max_y)`; if `val<=0` set loc to −1. Then `kps = loc/2.0`, rescale `kps = kps/input_size*scale + center - scale/2` where `input_size=(192,256)`, `scale=(scale0, scale0*256/192)`, `center=(cx,cy)`.
- **`head_lateral_tilt_2d`:** gate nose/L_sh/R_sh score ≥0.3 else NaN; `mid=(L_sh+R_sh)/2`; `sdx=R_sh.x-L_sh.x` (|sdx|<1e-6→NaN); `lat=(nose.x-mid.x)*sign(sdx)`; `up=-(nose.y-mid.y)`; return `degrees(atan2(lat,up))`.
- **`coco17_to_h36m17`** (visualization reindex, kept in the "angles" stage): pelvis=(L_hip+R_hip)/2, thorax=(L_sh+R_sh)/2, spine=(pelvis+thorax)/2; H36M indices per `src/pose3d.py::COCO_TO_H36M`.
- **`ort` CoreML builder** (verbatim methods): `with_model_format(ModelFormat::MLProgram)`, `with_compute_units(ComputeUnits::All)`, `with_static_input_shapes(true)`, `with_model_cache_dir(impl ToString)`, `with_specialization_strategy(SpecializationStrategy::FastPrediction)`, `with_subgraphs(true)`. Enums live under `ort::ep::coreml`.

**Paths:**
- Main repo (Python, `uv`): `/Users/thatt/Dev/ai_project/new-workout-ai`
- Rust crate: `/Users/thatt/Dev/rust_project/pose-bench`

**Honest expectation:** the two `*.run` stages will match within noise (same native ORT+CoreML); Rust's only measurable wins are in the glue. The benchmark quantifies that per stage — that is the deliverable, not a Rust speed victory.

---

## File structure

**Rust crate `pose-bench/`:**
```
Cargo.toml                       # ort + serde + serde_json + anyhow
models/                          # copied ONNX (gitignored)
data/                            # copied fixture .bin/.json + Python ref (gitignored)
coreml_cache/                    # CoreML compiled-model cache (gitignored)
out/                             # rust_pose.json, bench markdown (gitignored)
src/
  lib.rs                         # pub mod re-exports
  session.rs                     # build_session() — CoreML EP + threads
  coco.rs                        # COCO-17 index constants
  imageops.rs                    # letterbox_bgr(), affine_crop_bgr() + bilinear
  yolox.rs                       # preprocess / run / postprocess (detection)
  rtmpose.rs                     # preprocess / run / postprocess (keypoints)
  angles.rs                      # coco17_to_h36m17 + head_lateral_tilt_2d
  pipeline.rs                    # infer_frame() — full chain (untimed)
  timing.rs                      # StageTimer (mean/p95)
  bin/
    smoke.rs                     # prove CoreML session builds + runs
    dump.rs                      # write out/rust_pose.json for the gate
    bench.rs                     # the 8-stage benchmark harness
```

**Main repo additions (Python):**
```
scripts/export_fixture_and_reference.py   # decode fixture → BGR .bin + Pose2D ref JSON
scripts/profile_pose2d_breakdown.py       # Python 8-stage timing harness
scripts/compare_pose_parity.py            # correctness gate (Rust vs Python ref)
docs/perf/2026-06-07-rust-vs-python-2d.md # comparison writeup
data/neck_stretch_01_bgr.bin              # raw HxWx3 BGR u8 (generated, gitignored if large)
data/neck_stretch_01_meta.json            # {"h":H,"w":W}
data/neck_stretch_01_pose_ref.json        # {"keypoints":[[x,y]*17],"scores":[*17]}
```

---

## Phase 0 — Fixture + reference (Python, main repo)

### Task 0.1: Export a byte-identical fixture and the Python keypoint reference

Both languages must consume identical input pixels, so we decode the JPEG once (cv2, BGR) to a raw buffer and also capture the Python `Pose2D` keypoints as the parity reference.

**Files:**
- Create: `/Users/thatt/Dev/ai_project/new-workout-ai/scripts/export_fixture_and_reference.py`

- [ ] **Step 1: Write the script**

```python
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
    print(f"[export] wrote {REF.name}: "
          f"kps[0]={kps[0].tolist()} score[0]={scores[0]:.3f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run: `cd /Users/thatt/Dev/ai_project/new-workout-ai && uv run python scripts/export_fixture_and_reference.py`
Expected: prints the buffer dims and a non-degenerate `kps[0]`/`score[0]`; creates `data/neck_stretch_01_bgr.bin`, `_meta.json`, `_pose_ref.json`. (First run compiles CoreML models; may take a few seconds.)

- [ ] **Step 3: Sanity-check the outputs**

Run: `cd /Users/thatt/Dev/ai_project/new-workout-ai && uv run python -c "import json,os; m=json.load(open('data/neck_stretch_01_meta.json')); print('bytes', os.path.getsize('data/neck_stretch_01_bgr.bin'), 'expected', m['h']*m['w']*3); r=json.load(open('data/neck_stretch_01_pose_ref.json')); print('nkps', len(r['keypoints']), 'nscores', len(r['scores']))"`
Expected: `bytes` equals `h*w*3`; `nkps 17`, `nscores 17`.

- [ ] **Step 4: Commit**

```bash
cd /Users/thatt/Dev/ai_project/new-workout-ai
git add scripts/export_fixture_and_reference.py
git commit -m "feat(bench): export byte-identical fixture + Pose2D parity reference"
```

---

## Phase 1 — Crate scaffolding + CoreML session (Rust)

### Task 1.1: Scaffold the crate and copy assets

**Files:**
- Create: `/Users/thatt/Dev/rust_project/pose-bench/` (cargo crate)

- [ ] **Step 1: Create the crate**

```bash
cd /Users/thatt/Dev/rust_project
cargo new --bin pose-bench
cd pose-bench
mkdir -p models data out coreml_cache src/bin
```

- [ ] **Step 2: Write `Cargo.toml`**

```toml
[package]
name = "pose-bench"
version = "0.1.0"
edition = "2021"

[dependencies]
ort = { version = "=2.0.0-rc.12", features = ["coreml", "ndarray"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
anyhow = "1"

[profile.release]
opt-level = 3
lto = "thin"

[[bin]]
name = "smoke"
path = "src/bin/smoke.rs"

[[bin]]
name = "dump"
path = "src/bin/dump.rs"

[[bin]]
name = "bench"
path = "src/bin/bench.rs"
```

- [ ] **Step 3: Write `.gitignore`**

```
/target
/models
/data
/out
/coreml_cache
```

- [ ] **Step 4: Copy ONNX models + fixture assets from the main repo**

```bash
cd /Users/thatt/Dev/rust_project/pose-bench
MAIN=/Users/thatt/Dev/ai_project/new-workout-ai
cp "$MAIN/models/rtmlib_cache/hub/checkpoints/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx" models/yolox_m.onnx
cp "$MAIN/models/rtmlib_cache/hub/checkpoints/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx" models/rtmpose_m.onnx
cp "$MAIN/data/neck_stretch_01_bgr.bin" data/
cp "$MAIN/data/neck_stretch_01_meta.json" data/
cp "$MAIN/data/neck_stretch_01_pose_ref.json" data/
ls -la models data
```
Expected: `models/yolox_m.onnx`, `models/rtmpose_m.onnx`, and the three `data/` files exist.

- [ ] **Step 5: Replace `src/main.rs` with a placeholder and verify the toolchain builds**

Overwrite `src/main.rs`:
```rust
fn main() {
    println!("pose-bench scaffold");
}
```

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo build 2>&1 | tail -20`
Expected: ort downloads a prebuilt ONNX Runtime (first build only; needs network), then build succeeds. If it fails to fetch the binary, that is an environment/network issue to resolve before continuing.

- [ ] **Step 6: Commit**

```bash
cd /Users/thatt/Dev/rust_project/pose-bench
git add -A
git commit -m "chore: scaffold pose-bench crate (ort + assets)"
```

### Task 1.2: `session.rs` — CoreML session builder

**Files:**
- Create: `/Users/thatt/Dev/rust_project/pose-bench/src/session.rs`
- Modify: `/Users/thatt/Dev/rust_project/pose-bench/src/lib.rs`

- [ ] **Step 1: Write `lib.rs`**

```rust
pub mod angles;
pub mod coco;
pub mod imageops;
pub mod pipeline;
pub mod rtmpose;
pub mod session;
pub mod timing;
pub mod yolox;
```

(Empty stub files will be created as later tasks add each module; if `cargo build` complains about a missing module before its task, create the file with a `// placeholder` line. Create empty `coco.rs`, `angles.rs`, `imageops.rs`, `pipeline.rs`, `rtmpose.rs`, `timing.rs`, `yolox.rs` now with a single `// placeholder` comment so the crate compiles.)

- [ ] **Step 2: Write `session.rs`**

```rust
//! ONNX Runtime session construction with the CoreML execution provider,
//! mirroring `src/pose2d.py`'s `_COREML_PROVIDER` config so the Rust and Python
//! benchmarks run the identical native graph on the Apple Neural Engine.

use anyhow::Result;
use ort::ep::{self, coreml::{ComputeUnits, ModelFormat, SpecializationStrategy}};
use ort::ep::ExecutionProvider;
use ort::session::{builder::GraphOptimizationLevel, Session};

pub enum Accel {
    CoreML,
    Cpu,
}

/// Build a Session for `model_path`. With `Accel::CoreML`, registers the CoreML
/// EP with the same options Python uses (MLProgram, static input shapes, ALL
/// compute units, persisted model cache, FastPrediction) plus a CPU fallback.
/// Threads are pinned to intra=2 / inter=1 to match Pose2D.
pub fn build_session(model_path: &str, accel: Accel, cache_dir: &str) -> Result<Session> {
    let builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(2)?
        .with_inter_threads(1)?;

    let builder = match accel {
        Accel::CoreML => {
            std::fs::create_dir_all(cache_dir)?;
            let coreml = ep::CoreML::default()
                .with_model_format(ModelFormat::MLProgram)
                .with_compute_units(ComputeUnits::All)
                .with_static_input_shapes(true)
                .with_model_cache_dir(cache_dir.to_string())
                .with_specialization_strategy(SpecializationStrategy::FastPrediction)
                .with_subgraphs(true);
            anyhow::ensure!(
                coreml.is_available(),
                "ONNX Runtime was not built with CoreML support"
            );
            builder.with_execution_providers([coreml.build()])?
        }
        Accel::Cpu => builder,
    };

    Ok(builder.commit_from_file(model_path)?)
}
```

- [ ] **Step 3: Build**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo build 2>&1 | tail -30`
Expected: compiles. If an enum path or method name differs in your resolved `ort` (e.g. `ep::coreml::ComputeUnits` vs a re-export, or `is_available()` returning `bool` vs `Result<bool>`), run `cargo doc -p ort --no-deps --open` and adjust the import/signature — the six builder method names above are verbatim from `ort` 2.0.0-rc.12 source.

- [ ] **Step 4: Commit**

```bash
cd /Users/thatt/Dev/rust_project/pose-bench
git add -A && git commit -m "feat: CoreML session builder mirroring Pose2D config"
```

### Task 1.3: `smoke.rs` — prove CoreML builds, runs, and locks the run/extract API

This is the integration de-risk: it confirms the EP registers, the YOLOX graph runs on CoreML without the dynamic-shape crash, and pins the exact `run` / tensor-extract call shape used by every later task.

**Files:**
- Create: `/Users/thatt/Dev/rust_project/pose-bench/src/bin/smoke.rs`

- [ ] **Step 1: Write `smoke.rs`**

```rust
//! Smoke test: build a CoreML YOLOX session, run one zeroed frame, print output
//! shapes. Proves CoreML + static-input-shapes works and locks the ort run/extract API.

use anyhow::Result;
use ort::value::Tensor;
use pose_bench::session::{build_session, Accel};

fn main() -> Result<()> {
    let mut sess = build_session("models/yolox_m.onnx", Accel::CoreML, "coreml_cache")?;
    println!("session built.");

    let data = vec![0f32; 1 * 3 * 640 * 640];
    let input = Tensor::from_array(([1usize, 3, 640, 640], data))?;
    let outputs = sess.run(ort::inputs!["input" => input])?;

    // Lock the extract API here. In ort 2.0.0-rc.12, `try_extract_tensor::<T>()`
    // returns `(Shape, &[T])`. If your version instead exposes `try_extract_array`
    // (ndarray view), use `.as_slice().unwrap()` to get `&[T]`.
    let (dets_shape, dets) = outputs["dets"].try_extract_tensor::<f32>()?;
    let (labels_shape, _labels) = outputs["labels"].try_extract_tensor::<i64>()?;
    println!("dets shape {:?} (len {})", dets_shape, dets.len());
    println!("labels shape {:?}", labels_shape);
    Ok(())
}
```

- [ ] **Step 2: Run it**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo run --release --bin smoke 2>&1 | tail -30`
Expected: prints input `input`, outputs `dets`/`labels`, and `dets shape [1, N, 5]` for some N (often 0 on a black frame — that's fine; the point is no crash). **If it panics on a dynamic/zero shape, CoreML static-input-shapes is not taking effect** — re-check `with_static_input_shapes(true)` and that the CPU fallback EP is present.

- [ ] **Step 3: If the extract API differed, propagate the fix**

If you changed `try_extract_tensor` → `try_extract_array` (or the destructure shape) to compile, note the exact working form here in a comment at the top of `smoke.rs`; later tasks reuse it verbatim.

- [ ] **Step 4: Commit**

```bash
cd /Users/thatt/Dev/rust_project/pose-bench
git add -A && git commit -m "feat: CoreML smoke test (locks run/extract API)"
```

---

## Phase 2 — Pure-logic units (TDD)

### Task 2.1: `coco.rs` — index constants

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/coco.rs`

- [ ] **Step 1: Write `coco.rs`**

```rust
//! COCO-17 keypoint indices (mirrors src/analysis/angles.py).
pub const NOSE: usize = 0;
pub const L_EAR: usize = 3;
pub const R_EAR: usize = 4;
pub const L_SHOULDER: usize = 5;
pub const R_SHOULDER: usize = 6;
pub const L_ELBOW: usize = 7;
pub const R_ELBOW: usize = 8;
pub const L_WRIST: usize = 9;
pub const R_WRIST: usize = 10;
pub const L_HIP: usize = 11;
pub const R_HIP: usize = 12;
pub const L_KNEE: usize = 13;
pub const R_KNEE: usize = 14;
pub const L_ANKLE: usize = 15;
pub const R_ANKLE: usize = 16;
pub const N_KPTS: usize = 17;
```

- [ ] **Step 2: Build + commit**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo build 2>&1 | tail -5`
Expected: compiles.
```bash
git add -A && git commit -m "feat: COCO-17 index constants"
```

### Task 2.2: `imageops.rs` — letterbox resize (cv2 INTER_LINEAR convention)

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/imageops.rs`

- [ ] **Step 1: Write the failing test**

Add to `src/imageops.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_pads_and_scales() {
        // 2x2 BGR image, distinct channels, upscaled into a tiny 4x4 canvas.
        // src pixel (0,0) = (10,20,30), (1,0)=(40,50,60), (0,1)=(70,80,90), (1,1)=(100,110,120)
        let src = vec![
            10u8, 20, 30, 40, 50, 60, // row 0
            70, 80, 90, 100, 110, 120, // row 1
        ];
        let (out, ratio) = letterbox_bgr(&src, 2, 2, 4);
        assert_eq!(out.len(), 4 * 4 * 3);
        assert!((ratio - 2.0).abs() < 1e-6); // min(4/2,4/2)=2
        // The padded region (rows/cols >= 2*ratio=4 -> none here since 2*2=4 fills it)
        // Top-left output pixel should be near the src top-left color.
        assert!((out[0] as i32 - 10).abs() <= 2);
    }

    #[test]
    fn letterbox_fills_pad_with_114() {
        // 4x2 (h=4,w=2) into 4x4: ratio=min(4/4,4/2)=1 -> resized is 4x2, cols 2..4 padded.
        let src = vec![5u8; 4 * 2 * 3];
        let (out, ratio) = letterbox_bgr(&src, 4, 2, 4);
        assert!((ratio - 1.0).abs() < 1e-6);
        // pixel at row 0, col 3 (padded) -> 114
        let idx = (0 * 4 + 3) * 3;
        assert_eq!(out[idx], 114);
    }
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib imageops 2>&1 | tail -15`
Expected: FAIL (`letterbox_bgr` not found).

- [ ] **Step 3: Write the implementation**

Prepend to `src/imageops.rs` (above the test module):
```rust
//! Pure-Rust image ops for the pose pipeline: a cv2-INTER_LINEAR-style letterbox
//! resize (YOLOX) and the RTMPose top-down affine crop. Scalar implementations —
//! the benchmark's preprocess stage therefore measures scalar Rust vs SIMD OpenCV,
//! which is called out in the writeup.

/// Bilinear sample one channel `c` of a BGR HxWx3 u8 image at floating (x,y),
/// cv2 convention (border value 0 outside the image).
#[inline]
fn sample_bilinear(src: &[u8], h: usize, w: usize, x: f32, y: f32, c: usize) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let dx = x - x0;
    let dy = y - y0;
    let x0 = x0 as isize;
    let y0 = y0 as isize;
    let get = |xi: isize, yi: isize| -> f32 {
        if xi < 0 || yi < 0 || xi >= w as isize || yi >= h as isize {
            0.0
        } else {
            src[((yi as usize * w + xi as usize) * 3) + c] as f32
        }
    };
    let v00 = get(x0, y0);
    let v10 = get(x0 + 1, y0);
    let v01 = get(x0, y0 + 1);
    let v11 = get(x0 + 1, y0 + 1);
    let top = v00 * (1.0 - dx) + v10 * dx;
    let bot = v01 * (1.0 - dx) + v11 * dx;
    top * (1.0 - dy) + bot * dy
}

/// Letterbox a BGR HxWx3 u8 image into a `dst`x`dst` BGR u8 canvas: scale by
/// `ratio = min(dst/h, dst/w)` keeping aspect, anchored top-left, pad with 114.
/// Returns (canvas, ratio). cv2 INTER_LINEAR maps dst pixel d to src coord
/// `(d + 0.5)/ratio - 0.5`.
pub fn letterbox_bgr(src: &[u8], h: usize, w: usize, dst: usize) -> (Vec<u8>, f32) {
    let ratio = (dst as f32 / h as f32).min(dst as f32 / w as f32);
    let rh = (h as f32 * ratio).round() as usize; // resized height
    let rw = (w as f32 * ratio).round() as usize; // resized width
    let mut out = vec![114u8; dst * dst * 3];
    for oy in 0..rh.min(dst) {
        let sy = (oy as f32 + 0.5) / ratio - 0.5;
        for ox in 0..rw.min(dst) {
            let sx = (ox as f32 + 0.5) / ratio - 0.5;
            for c in 0..3 {
                let v = sample_bilinear(src, h, w, sx, sy, c);
                out[(oy * dst + ox) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (out, ratio)
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib imageops 2>&1 | tail -15`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: cv2-style letterbox resize (YOLOX preprocess)"
```

### Task 2.3: `imageops.rs` — affine crop (RTMPose top-down)

**Files:**
- Modify: `/Users/thatt/Dev/rust_project/pose-bench/src/imageops.rs`

- [ ] **Step 1: Write the failing test**

Add inside the existing `tests` module:
```rust
#[test]
fn affine_crop_centers_and_scales() {
    // 8x8 solid image value 200 in all channels; crop a centered box.
    let src = vec![200u8; 8 * 8 * 3];
    // center=(4,4), scale0=8 -> s=192/8=24; samples well inside -> 200.
    let out = affine_crop_bgr(&src, 8, 8, (4.0, 4.0), 8.0);
    assert_eq!(out.len(), 256 * 192 * 3);
    // center output pixel (96,128) samples src (4,4) -> 200
    let idx = (128 * 192 + 96) * 3;
    assert_eq!(out[idx], 200);
}

#[test]
fn affine_crop_border_is_zero() {
    let src = vec![200u8; 8 * 8 * 3];
    // tiny scale0 so most of the 192x256 output samples outside the 8x8 src -> 0.
    let out = affine_crop_bgr(&src, 8, 8, (4.0, 4.0), 200.0);
    let corner = (0 * 192 + 0) * 3;
    assert_eq!(out[corner], 0);
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib imageops 2>&1 | tail -15`
Expected: FAIL (`affine_crop_bgr` not found).

- [ ] **Step 3: Write the implementation**

Add to `src/imageops.rs` (above the test module):
```rust
/// RTMPose top-down affine crop. With rot=0 the rtmlib warp reduces to a uniform
/// scale+translate: output is 192x256 BGR, `s = 192/scale0`, and output pixel
/// (ox,oy) samples src at `(cx + (ox-96)/s, cy + (oy-128)/s)`, bilinear, border 0.
/// `scale0` is the aspect-fixed bbox width (= 192/256 aspect); see preprocess.
pub const RTM_W: usize = 192;
pub const RTM_H: usize = 256;

pub fn affine_crop_bgr(src: &[u8], h: usize, w: usize, center: (f32, f32), scale0: f32) -> Vec<u8> {
    let (cx, cy) = center;
    let s = RTM_W as f32 / scale0;
    let mut out = vec![0u8; RTM_H * RTM_W * 3];
    for oy in 0..RTM_H {
        let sy = cy + (oy as f32 - 128.0) / s;
        for ox in 0..RTM_W {
            let sx = cx + (ox as f32 - 96.0) / s;
            for c in 0..3 {
                let v = sample_bilinear(src, h, w, sx, sy, c);
                out[(oy * RTM_W + ox) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib imageops 2>&1 | tail -15`
Expected: PASS (4 tests total).

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: RTMPose top-down affine crop (uniform scale+translate)"
```

### Task 2.4: `rtmpose.rs` — `bbox_to_center_scale` (aspect fix)

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/rtmpose.rs`

- [ ] **Step 1: Write the failing test**

Add to `src/rtmpose.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_scale_padding_and_aspect() {
        // bbox xyxy = (10,20,50,120) -> w=40,h=100, center=(30,70).
        // padding 1.25 -> scale=(50,125). aspect 192/256=0.75.
        // b_w=50, b_h=125 -> b_w > b_h*0.75=93.75? no -> scale0 = b_h*aspect = 93.75
        let (center, scale0) = bbox_to_center_scale([10.0, 20.0, 50.0, 120.0]);
        assert!((center.0 - 30.0).abs() < 1e-4);
        assert!((center.1 - 70.0).abs() < 1e-4);
        assert!((scale0 - 93.75).abs() < 1e-3);
    }
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib rtmpose 2>&1 | tail -15`
Expected: FAIL (`bbox_to_center_scale` not found).

- [ ] **Step 3: Write the implementation**

Prepend to `src/rtmpose.rs`:
```rust
//! RTMPose-m: top-down preprocess, ORT inference, and simcc arg-max decode.
//! Faithful port of rtmlib's RTMPose + pre/post processing (BGR in, mean/std in
//! BGR-channel order — required to match the Python reference keypoints).

use crate::imageops::{RTM_H, RTM_W};
use ort::session::Session;
use ort::value::Tensor;

const ASPECT: f32 = RTM_W as f32 / RTM_H as f32; // 0.75
const MEAN: [f32; 3] = [123.675, 116.28, 103.53]; // applied in BGR-channel order
const STD: [f32; 3] = [58.395, 57.12, 57.375];

/// bbox [x1,y1,x2,y2] -> (center (cx,cy), scale0) where scale0 is the aspect-fixed
/// box width. padding=1.25 (rtmlib default), then reshape to the 192:256 aspect.
pub fn bbox_to_center_scale(bbox: [f32; 4]) -> ((f32, f32), f32) {
    let [x1, y1, x2, y2] = bbox;
    let center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
    let bw = (x2 - x1) * 1.25;
    let bh = (y2 - y1) * 1.25;
    // top_down_affine aspect fix: if bw > bh*aspect keep bw else use bh*aspect.
    let scale0 = if bw > bh * ASPECT { bw } else { bh * ASPECT };
    (center, scale0)
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib rtmpose 2>&1 | tail -15`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: RTMPose bbox->center/scale with aspect fix"
```

### Task 2.5: `rtmpose.rs` — `build_input` (CHW BGR + mean/std)

**Files:**
- Modify: `/Users/thatt/Dev/rust_project/pose-bench/src/rtmpose.rs`

- [ ] **Step 1: Write the failing test**

Add to the `tests` module in `src/rtmpose.rs`:
```rust
#[test]
fn build_input_normalizes_bgr_in_channel_order() {
    // 192x256 crop, every pixel B=123.675-ish... use integer 124,116,104.
    let crop = {
        let mut v = vec![0u8; RTM_H * RTM_W * 3];
        for p in v.chunks_mut(3) {
            p[0] = 124; // B
            p[1] = 116; // G
            p[2] = 104; // R
        }
        v
    };
    let inp = build_input(&crop); // CHW, len 3*256*192
    assert_eq!(inp.len(), 3 * RTM_H * RTM_W);
    // channel 0 (B) first pixel = (124-123.675)/58.395
    let b0 = (124.0 - 123.675) / 58.395;
    assert!((inp[0] - b0).abs() < 1e-4);
    // channel 1 (G) first pixel at offset H*W
    let g0 = (116.0 - 116.28) / 57.12;
    assert!((inp[RTM_H * RTM_W] - g0).abs() < 1e-4);
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib rtmpose 2>&1 | tail -15`
Expected: FAIL (`build_input` not found).

- [ ] **Step 3: Write the implementation**

Add to `src/rtmpose.rs` (above tests):
```rust
/// HWC BGR u8 crop (192x256) -> CHW f32 tensor data, normalized `(px-mean)/std`
/// with mean/std indexed by BGR channel (channel 0 uses MEAN[0]) — exactly as
/// rtmlib does on the cv2 BGR image.
pub fn build_input(crop_bgr: &[u8]) -> Vec<f32> {
    let mut out = vec![0f32; 3 * RTM_H * RTM_W];
    for y in 0..RTM_H {
        for x in 0..RTM_W {
            let base = (y * RTM_W + x) * 3;
            for c in 0..3 {
                let v = (crop_bgr[base + c] as f32 - MEAN[c]) / STD[c];
                out[c * RTM_H * RTM_W + y * RTM_W + x] = v;
            }
        }
    }
    out
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib rtmpose 2>&1 | tail -15`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: RTMPose build_input (CHW BGR + mean/std)"
```

### Task 2.6: `rtmpose.rs` — `decode_simcc`

**Files:**
- Modify: `/Users/thatt/Dev/rust_project/pose-bench/src/rtmpose.rs`

- [ ] **Step 1: Write the failing test**

Add to the `tests` module:
```rust
#[test]
fn decode_simcc_known_peak() {
    let k = crate::coco::N_KPTS;
    let mut sx = vec![0f32; k * 384];
    let mut sy = vec![0f32; k * 512];
    // keypoint 0 peaks at x-bin 100, y-bin 200 with value 1.0
    sx[0 * 384 + 100] = 1.0;
    sy[0 * 512 + 200] = 1.0;
    // center=(50,60), scale0=192 -> scale=(192,256). input_size=(192,256).
    let (kps, scores) = decode_simcc(&sx, &sy, (50.0, 60.0), 192.0);
    // loc = (100,200)/2 = (50,100); kps = loc/input*scale + center - scale/2
    // x: 50/192*192 + 50 - 96 = 50 + 50 - 96 = 4
    // y: 100/256*256 + 60 - 128 = 100 + 60 - 128 = 32
    assert!((kps[0][0] - 4.0).abs() < 1e-3);
    assert!((kps[0][1] - 32.0).abs() < 1e-3);
    assert!((scores[0] - 1.0).abs() < 1e-6); // 0.5*(1+1)
    // a keypoint with all-zero simcc -> val<=0 -> loc set to -1 then rescaled
    assert!(scores[1] <= 0.0);
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib rtmpose 2>&1 | tail -15`
Expected: FAIL (`decode_simcc` not found).

- [ ] **Step 3: Write the implementation**

Add to `src/rtmpose.rs` (above tests):
```rust
use crate::coco::N_KPTS;

const SX_BINS: usize = 384;
const SY_BINS: usize = 512;
const SPLIT: f32 = 2.0;

#[inline]
fn argmax(slice: &[f32]) -> (usize, f32) {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    (bi, bv)
}

/// Decode simcc_x (K*384) + simcc_y (K*512) into image-space keypoints + scores.
/// Mirrors rtmlib get_simcc_maximum + RTMPose.postprocess rescale.
pub fn decode_simcc(
    simcc_x: &[f32],
    simcc_y: &[f32],
    center: (f32, f32),
    scale0: f32,
) -> ([[f32; 2]; N_KPTS], [f32; N_KPTS]) {
    let scale = (scale0, scale0 * RTM_H as f32 / RTM_W as f32); // (w,h) aspect-consistent
    let mut kps = [[0f32; 2]; N_KPTS];
    let mut scores = [0f32; N_KPTS];
    for k in 0..N_KPTS {
        let (xi, mvx) = argmax(&simcc_x[k * SX_BINS..(k + 1) * SX_BINS]);
        let (yi, mvy) = argmax(&simcc_y[k * SY_BINS..(k + 1) * SY_BINS]);
        let val = 0.5 * (mvx + mvy);
        // raw loc (before split); -1 if no response, matching rtmlib.
        let (mut lx, mut ly) = (xi as f32, yi as f32);
        if val <= 0.0 {
            lx = -1.0;
            ly = -1.0;
        }
        // split ratio then rescale: kps/input_size*scale + center - scale/2
        let px = lx / SPLIT;
        let py = ly / SPLIT;
        let x = px / RTM_W as f32 * scale.0 + center.0 - scale.0 / 2.0;
        let y = py / RTM_H as f32 * scale.1 + center.1 - scale.1 / 2.0;
        kps[k] = [x, y];
        scores[k] = val;
    }
    (kps, scores)
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib rtmpose 2>&1 | tail -15`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: RTMPose simcc arg-max decode + rescale"
```

### Task 2.7: `yolox.rs` — preprocess + postprocess (pure parts)

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/yolox.rs`

- [ ] **Step 1: Write the failing test**

Add to `src/yolox.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_input_is_chw_bgr_raw() {
        // 2x2x3 letterboxed canvas -> CHW, no normalization.
        let canvas = vec![
            1u8, 2, 3, 4, 5, 6, // row0: px(0,0)=(1,2,3) px(1,0)=(4,5,6)
            7, 8, 9, 10, 11, 12, // row1
        ];
        let inp = build_input(&canvas, 2);
        assert_eq!(inp.len(), 3 * 2 * 2);
        // channel 0 (B) = [1,4,7,10]
        assert_eq!(inp[0], 1.0);
        assert_eq!(inp[1], 4.0);
        assert_eq!(inp[2], 7.0);
        assert_eq!(inp[3], 10.0);
    }

    #[test]
    fn postprocess_filters_and_scales() {
        // dets: two boxes, scores 0.9 and 0.1; ratio 0.5 -> boxes/0.5 = *2.
        let dets = vec![
            10.0, 20.0, 30.0, 40.0, 0.9, // keep
            1.0, 2.0, 3.0, 4.0, 0.1, // drop (<=0.3)
        ];
        let boxes = postprocess(&dets, 2, 0.5);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0], [20.0, 40.0, 60.0, 80.0, 0.9]);
    }
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib yolox 2>&1 | tail -15`
Expected: FAIL (`build_input`/`postprocess` not found).

- [ ] **Step 3: Write the implementation**

Prepend to `src/yolox.rs`:
```rust
//! YOLOX-m human detector. ONNX has NMS baked in (outputs dets[1,N,5]+labels),
//! so postprocess is just rescale + score gate (rtmlib "nms-in-model" branch).

use ort::session::Session;
use ort::value::Tensor;

pub const DET_SIZE: usize = 640;
const SCORE_THR: f32 = 0.3;

/// Letterboxed `size`x`size` BGR u8 canvas -> CHW f32 (raw 0-255, no mean/std).
pub fn build_input(canvas_bgr: &[u8], size: usize) -> Vec<f32> {
    let mut out = vec![0f32; 3 * size * size];
    for y in 0..size {
        for x in 0..size {
            let base = (y * size + x) * 3;
            for c in 0..3 {
                out[c * size * size + y * size + x] = canvas_bgr[base + c] as f32;
            }
        }
    }
    out
}

/// dets flat slice (N*5: x1,y1,x2,y2,score) -> boxes with score>0.3, coords
/// divided by the letterbox ratio, sorted by score descending.
pub fn postprocess(dets: &[f32], n: usize, ratio: f32) -> Vec<[f32; 5]> {
    let mut boxes: Vec<[f32; 5]> = Vec::new();
    for i in 0..n {
        let s = dets[i * 5 + 4];
        if s > SCORE_THR {
            boxes.push([
                dets[i * 5] / ratio,
                dets[i * 5 + 1] / ratio,
                dets[i * 5 + 2] / ratio,
                dets[i * 5 + 3] / ratio,
                s,
            ]);
        }
    }
    boxes.sort_by(|a, b| b[4].partial_cmp(&a[4]).unwrap());
    boxes
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib yolox 2>&1 | tail -15`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: YOLOX build_input + nms-in-model postprocess"
```

### Task 2.8: `angles.rs` — reindex + head_lateral_tilt_2d

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/angles.rs`

- [ ] **Step 1: Write the failing test**

Add to `src/angles.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::coco::*;

    fn zeros() -> ([[f32; 2]; 17], [f32; 17]) {
        ([[0.0; 2]; 17], [1.0; 17])
    }

    #[test]
    fn tilt_upright_is_zero() {
        let (mut kps, scores) = zeros();
        kps[L_SHOULDER] = [-10.0, 0.0];
        kps[R_SHOULDER] = [10.0, 0.0];
        kps[NOSE] = [0.0, -20.0]; // directly above mid-shoulder (y up = negative)
        let t = head_lateral_tilt_2d(&kps, &scores);
        assert!(t.abs() < 1e-3);
    }

    #[test]
    fn tilt_toward_right_is_positive() {
        let (mut kps, scores) = zeros();
        kps[L_SHOULDER] = [-10.0, 0.0];
        kps[R_SHOULDER] = [10.0, 0.0]; // shoulder_dx > 0
        kps[NOSE] = [10.0, -20.0]; // nose shifted toward +x (R side)
        let t = head_lateral_tilt_2d(&kps, &scores);
        assert!(t > 0.0);
    }

    #[test]
    fn tilt_nan_when_low_conf() {
        let (kps, mut scores) = zeros();
        scores[NOSE] = 0.1;
        assert!(head_lateral_tilt_2d(&kps, &scores).is_nan());
    }

    #[test]
    fn reindex_pelvis_is_hip_midpoint() {
        let (mut kps, scores) = zeros();
        kps[L_HIP] = [4.0, 10.0];
        kps[R_HIP] = [6.0, 12.0];
        let h = coco17_to_h36m17(&kps, &scores);
        assert!((h[0][0] - 5.0).abs() < 1e-6); // pelvis x
        assert!((h[0][1] - 11.0).abs() < 1e-6); // pelvis y
    }
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib angles 2>&1 | tail -15`
Expected: FAIL (functions not found).

- [ ] **Step 3: Write the implementation**

Prepend to `src/angles.rs`:
```rust
//! 2D measurement port: head_lateral_tilt_2d (canonical) + the COCO->H36M
//! reindex used by the visualization path (kept in the "angles" benchmark stage).

use crate::coco::*;

/// Signed head-lateral-tilt in degrees from nose + shoulders. NaN if any of
/// nose/L_sh/R_sh score < 0.3 or shoulders coincident. Mirrors angles.py.
pub fn head_lateral_tilt_2d(kps: &[[f32; 2]; 17], scores: &[f32; 17]) -> f32 {
    if scores[NOSE] < 0.3 || scores[L_SHOULDER] < 0.3 || scores[R_SHOULDER] < 0.3 {
        return f32::NAN;
    }
    let l = kps[L_SHOULDER];
    let r = kps[R_SHOULDER];
    let n = kps[NOSE];
    let mid = [(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5];
    let sdx = r[0] - l[0];
    if sdx.abs() < 1e-6 {
        return f32::NAN;
    }
    let head_dx = n[0] - mid[0];
    let head_dy = n[1] - mid[1];
    let lat = head_dx * if sdx > 0.0 { 1.0 } else { -1.0 };
    let up = -head_dy;
    if lat == 0.0 && up == 0.0 {
        return f32::NAN;
    }
    lat.atan2(up).to_degrees()
}

/// COCO-17 (x,y)+score -> H36M-17 (x,y,score). Mirrors pose3d.coco17_to_h36m17.
pub fn coco17_to_h36m17(kps: &[[f32; 2]; 17], scores: &[f32; 17]) -> [[f32; 3]; 17] {
    let mid = |a: usize, b: usize| [(kps[a][0] + kps[b][0]) * 0.5, (kps[a][1] + kps[b][1]) * 0.5];
    let pelvis = mid(L_HIP, R_HIP);
    let thorax = mid(L_SHOULDER, R_SHOULDER);
    let spine = [(pelvis[0] + thorax[0]) * 0.5, (pelvis[1] + thorax[1]) * 0.5];
    let s2 = |a: usize, b: usize| scores[a].min(scores[b]);
    let mut out = [[0f32; 3]; 17];
    let put = |o: &mut [[f32; 3]; 17], i: usize, p: [f32; 2], sc: f32| {
        o[i] = [p[0], p[1], sc];
    };
    put(&mut out, 0, pelvis, s2(L_HIP, R_HIP));
    put(&mut out, 1, kps[R_HIP], scores[R_HIP]);
    put(&mut out, 2, kps[R_KNEE], scores[R_KNEE]);
    put(&mut out, 3, kps[R_ANKLE], scores[R_ANKLE]);
    put(&mut out, 4, kps[L_HIP], scores[L_HIP]);
    put(&mut out, 5, kps[L_KNEE], scores[L_KNEE]);
    put(&mut out, 6, kps[L_ANKLE], scores[L_ANKLE]);
    put(&mut out, 7, spine, scores[L_SHOULDER].min(scores[R_SHOULDER]).min(s2(L_HIP, R_HIP)));
    put(&mut out, 8, thorax, s2(L_SHOULDER, R_SHOULDER));
    put(&mut out, 9, kps[NOSE], scores[NOSE]);
    put(&mut out, 10, kps[NOSE], scores[NOSE]);
    put(&mut out, 11, kps[L_SHOULDER], scores[L_SHOULDER]);
    put(&mut out, 12, kps[L_ELBOW], scores[L_ELBOW]);
    put(&mut out, 13, kps[L_WRIST], scores[L_WRIST]);
    put(&mut out, 14, kps[R_SHOULDER], scores[R_SHOULDER]);
    put(&mut out, 15, kps[R_ELBOW], scores[R_ELBOW]);
    put(&mut out, 16, kps[R_WRIST], scores[R_WRIST]);
    out
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib angles 2>&1 | tail -15`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: head_lateral_tilt_2d + coco17->h36m17 reindex"
```

---

## Phase 3 — Inference wiring + full pipeline

### Task 3.1: `yolox.rs` + `rtmpose.rs` — the `run` (inference) functions

**Files:**
- Modify: `/Users/thatt/Dev/rust_project/pose-bench/src/yolox.rs`
- Modify: `/Users/thatt/Dev/rust_project/pose-bench/src/rtmpose.rs`

- [ ] **Step 1: Add `run` to `yolox.rs`**

Add (above the test module). Use the extract form confirmed in Task 1.3's smoke test:
```rust
/// Run YOLOX on a CHW f32 input of length 3*640*640. Returns (dets flat Vec, N).
pub fn run(sess: &mut Session, input: Vec<f32>) -> anyhow::Result<(Vec<f32>, usize)> {
    let t = Tensor::from_array(([1usize, 3, DET_SIZE, DET_SIZE], input))?;
    let outputs = sess.run(ort::inputs!["input" => t])?;
    let (shape, dets) = outputs["dets"].try_extract_tensor::<f32>()?;
    let n = shape[1] as usize; // dets shape [1, N, 5]
    Ok((dets.to_vec(), n))
}
```

- [ ] **Step 2: Add `run` to `rtmpose.rs`**

Add (above the test module):
```rust
/// Run RTMPose on a CHW f32 input of length 3*256*192. Returns (simcc_x, simcc_y).
pub fn run(sess: &mut Session, input: Vec<f32>) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let t = Tensor::from_array(([1usize, 3, RTM_H, RTM_W], input))?;
    let outputs = sess.run(ort::inputs!["input" => t])?;
    let (_sx_shape, sx) = outputs["simcc_x"].try_extract_tensor::<f32>()?;
    let (_sy_shape, sy) = outputs["simcc_y"].try_extract_tensor::<f32>()?;
    Ok((sx.to_vec(), sy.to_vec()))
}
```

- [ ] **Step 3: Build**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo build 2>&1 | tail -20`
Expected: compiles. If `try_extract_tensor` / `shape[1]` indexing differs from what compiled in Task 1.3, mirror the working form here.

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: YOLOX + RTMPose ORT inference functions"
```

### Task 3.2: `pipeline.rs` — `infer_frame` full chain

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/pipeline.rs`

- [ ] **Step 1: Write `pipeline.rs`**

```rust
//! Full single-frame chain: BGR frame -> (keypoints, scores). Calls the same
//! sub-functions the benchmark times, but untimed — used by `dump` for the gate.

use crate::coco::N_KPTS;
use crate::imageops::{affine_crop_bgr, letterbox_bgr};
use crate::{rtmpose, yolox};
use ort::session::Session;

pub struct Frame {
    pub keypoints: [[f32; 2]; N_KPTS],
    pub scores: [f32; N_KPTS],
}

/// Run YOLOX -> top bbox -> RTMPose on one BGR HxWx3 frame. If no detection
/// passes the score gate, returns all-zero keypoints (matches Pose2D.infer).
pub fn infer_frame(
    yolox_sess: &mut Session,
    rtmpose_sess: &mut Session,
    bgr: &[u8],
    h: usize,
    w: usize,
) -> anyhow::Result<Frame> {
    let (canvas, ratio) = letterbox_bgr(bgr, h, w, yolox::DET_SIZE);
    let yin = yolox::build_input(&canvas, yolox::DET_SIZE);
    let (dets, n) = yolox::run(yolox_sess, yin)?;
    let boxes = yolox::postprocess(&dets, n, ratio);

    if boxes.is_empty() {
        return Ok(Frame {
            keypoints: [[0.0; 2]; N_KPTS],
            scores: [0.0; N_KPTS],
        });
    }

    let bbox = [boxes[0][0], boxes[0][1], boxes[0][2], boxes[0][3]];
    let (center, scale0) = rtmpose::bbox_to_center_scale(bbox);
    let crop = affine_crop_bgr(bgr, h, w, center, scale0);
    let rin = rtmpose::build_input(&crop);
    let (sx, sy) = rtmpose::run(rtmpose_sess, rin)?;
    let (keypoints, scores) = rtmpose::decode_simcc(&sx, &sy, center, scale0);
    Ok(Frame { keypoints, scores })
}
```

- [ ] **Step 2: Build**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo build 2>&1 | tail -20`
Expected: compiles.

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "feat: full-frame inference pipeline (infer_frame)"
```

---

## Phase 4 — Correctness gate

### Task 4.1: `dump.rs` — write Rust keypoints for the fixture

**Files:**
- Create: `/Users/thatt/Dev/rust_project/pose-bench/src/bin/dump.rs`

- [ ] **Step 1: Write `dump.rs`**

```rust
//! Run the Rust pipeline on the byte-identical fixture and write out/rust_pose.json
//! for the cross-language parity gate.

use anyhow::Result;
use pose_bench::pipeline::infer_frame;
use pose_bench::session::{build_session, Accel};
use serde::Deserialize;
use std::fs;

#[derive(Deserialize)]
struct Meta {
    h: usize,
    w: usize,
}

fn main() -> Result<()> {
    let meta: Meta = serde_json::from_slice(&fs::read("data/neck_stretch_01_meta.json")?)?;
    let bgr = fs::read("data/neck_stretch_01_bgr.bin")?;
    assert_eq!(bgr.len(), meta.h * meta.w * 3, "fixture size mismatch");

    let mut yolox_sess = build_session("models/yolox_m.onnx", Accel::CoreML, "coreml_cache")?;
    let mut rtmpose_sess = build_session("models/rtmpose_m.onnx", Accel::CoreML, "coreml_cache")?;

    let frame = infer_frame(&mut yolox_sess, &mut rtmpose_sess, &bgr, meta.h, meta.w)?;

    let kps: Vec<[f32; 2]> = frame.keypoints.to_vec();
    let scores: Vec<f32> = frame.scores.to_vec();
    let json = serde_json::json!({ "keypoints": kps, "scores": scores });
    fs::create_dir_all("out")?;
    fs::write("out/rust_pose.json", serde_json::to_string_pretty(&json)?)?;
    println!("wrote out/rust_pose.json  kps[0]={:?} score[0]={:.3}", kps[0], scores[0]);
    Ok(())
}
```

- [ ] **Step 2: Run it**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo run --release --bin dump 2>&1 | tail -10`
Expected: prints a plausible `kps[0]` (within the image, not all zeros) and `score[0]` > 0.3; writes `out/rust_pose.json`.

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "feat: dump Rust keypoints for parity gate"
```

### Task 4.2: `compare_pose_parity.py` — the gate (Python, main repo)

**Files:**
- Create: `/Users/thatt/Dev/ai_project/new-workout-ai/scripts/compare_pose_parity.py`

- [ ] **Step 1: Write the script**

```python
"""Correctness gate: compare Rust keypoints against the Python Pose2D reference.
Asserts <=2 px position error and <=0.05 score error on joints the reference
considers visible (score >= 0.3).

Run: uv run python scripts/compare_pose_parity.py /Users/thatt/Dev/rust_project/pose-bench/out/rust_pose.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF = PROJECT_ROOT / "data" / "neck_stretch_01_pose_ref.json"

PX_TOL = 2.0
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
```

- [ ] **Step 2: Run the gate**

Run: `cd /Users/thatt/Dev/ai_project/new-workout-ai && uv run python scripts/compare_pose_parity.py /Users/thatt/Dev/rust_project/pose-bench/out/rust_pose.json`
Expected: `PARITY: PASS` with max px error ≤ 2.0 and max score error ≤ 0.05.

- [ ] **Step 3: If parity FAILS, debug before proceeding**

Diagnose in this order (each is a known parity lever):
1. **Channel order** — confirm the fixture `.bin` is BGR and both `build_input`s keep BGR; confirm RTMPose mean/std are applied in BGR-channel order (Task 2.5).
2. **Affine sampling** — large errors on all joints suggest the crop is off; re-check `affine_crop_bgr` (center/scale, the `(ox-96)/s`/`(oy-128)/s` offsets) and `bbox_to_center_scale` aspect fix.
3. **Letterbox/ratio** — a consistent offset/scale on all joints points at the YOLOX bbox; check `ratio` and the cv2 `(d+0.5)/ratio-0.5` sampling.
4. **simcc decode** — single-joint outliers suggest an argmax/rescale bug (Task 2.6).
Re-run the gate after each fix. Do not proceed to benchmarking until it passes — timings on a wrong port are meaningless.

- [ ] **Step 4: Commit**

```bash
cd /Users/thatt/Dev/ai_project/new-workout-ai
git add scripts/compare_pose_parity.py
git commit -m "test(bench): cross-language keypoint parity gate"
```

---

## Phase 5 — Benchmark harnesses

### Task 5.1: `timing.rs` — stage timer

**Files:**
- Create (overwrite placeholder): `/Users/thatt/Dev/rust_project/pose-bench/src/timing.rs`

- [ ] **Step 1: Write the failing test**

```rust
//! Per-stage wall-clock collection with mean / p95 (p95 index matches
//! profile_pipeline.py: sorted[int(0.95*(n-1))]).
use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Default)]
pub struct StageTimer {
    pub samples: BTreeMap<String, Vec<f64>>, // ms
}

impl StageTimer {
    pub fn new() -> Self {
        Self { samples: BTreeMap::new() }
    }
    pub fn record(&mut self, stage: &str, d: Duration) {
        self.samples
            .entry(stage.to_string())
            .or_default()
            .push(d.as_secs_f64() * 1000.0);
    }
    /// (mean_ms, p95_ms) for a stage.
    pub fn stats(&self, stage: &str) -> Option<(f64, f64)> {
        let v = self.samples.get(stage)?;
        if v.is_empty() {
            return None;
        }
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let mut s = v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p95 = s[((0.95 * (s.len() as f64 - 1.0)) as usize).min(s.len() - 1)];
        Some((mean, p95))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mean_and_p95() {
        let mut t = StageTimer::new();
        for ms in [1u64, 2, 3, 4, 100] {
            t.record("x", Duration::from_millis(ms));
        }
        let (mean, p95) = t.stats("x").unwrap();
        assert!((mean - 22.0).abs() < 1e-6); // (1+2+3+4+100)/5
        assert!((p95 - 100.0).abs() < 1e-6); // index int(0.95*4)=3 -> sorted[3]=4? see note
    }
}
```

Note: with n=5, `int(0.95*4)=int(3.8)=3` → `sorted[3]=4`. Fix the assertion to `assert!((p95 - 4.0).abs() < 1e-6);` before running (the index formula intentionally matches the Python harness; 4.0 is correct).

- [ ] **Step 2: Run to verify it fails, then fix the assertion**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo test --lib timing 2>&1 | tail -15`
Expected: FAIL first (assertion expects 100.0). Change the p95 assertion to `4.0` per the note; rerun → PASS.

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "feat: stage timer with mean/p95 (matches Python p95 index)"
```

### Task 5.2: `bench.rs` — the 8-stage Rust harness

**Files:**
- Create: `/Users/thatt/Dev/rust_project/pose-bench/src/bin/bench.rs`

- [ ] **Step 1: Write `bench.rs`**

```rust
//! 8-stage CoreML benchmark of the 2D pose pipeline on the static fixture.
//! Stages: yolox.pre / yolox.run / yolox.post / rtm.pre / rtm.run / rtm.post /
//! angles / frame_total. Prints a table and appends a markdown block to out/bench.md.

use anyhow::Result;
use pose_bench::imageops::{affine_crop_bgr, letterbox_bgr};
use pose_bench::session::{build_session, Accel};
use pose_bench::timing::StageTimer;
use pose_bench::{angles, rtmpose, yolox};
use serde::Deserialize;
use std::fs;
use std::time::Instant;

#[derive(Deserialize)]
struct Meta { h: usize, w: usize }

const STAGES: [&str; 8] = [
    "yolox.preprocess", "yolox.run", "yolox.postprocess",
    "rtmpose.preprocess", "rtmpose.run", "rtmpose.postprocess",
    "angles", "frame_total",
];

fn main() -> Result<()> {
    let warmup: usize = std::env::var("WARMUP").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let frames: usize = std::env::var("FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(600);

    let meta: Meta = serde_json::from_slice(&fs::read("data/neck_stretch_01_meta.json")?)?;
    let bgr = fs::read("data/neck_stretch_01_bgr.bin")?;
    assert_eq!(bgr.len(), meta.h * meta.w * 3);
    let (h, w) = (meta.h, meta.w);

    let mut yolox_sess = build_session("models/yolox_m.onnx", Accel::CoreML, "coreml_cache")?;
    let mut rtmpose_sess = build_session("models/rtmpose_m.onnx", Accel::CoreML, "coreml_cache")?;

    let mut t = StageTimer::new();

    let run_frame = |ys: &mut ort::session::Session,
                     rs: &mut ort::session::Session,
                     t: &mut StageTimer,
                     time_it: bool|
     -> Result<()> {
        let f0 = Instant::now();

        let s = Instant::now();
        let (canvas, ratio) = letterbox_bgr(&bgr, h, w, yolox::DET_SIZE);
        let yin = yolox::build_input(&canvas, yolox::DET_SIZE);
        if time_it { t.record("yolox.preprocess", s.elapsed()); }

        let s = Instant::now();
        let (dets, n) = yolox::run(ys, yin)?;
        if time_it { t.record("yolox.run", s.elapsed()); }

        let s = Instant::now();
        let boxes = yolox::postprocess(&dets, n, ratio);
        if time_it { t.record("yolox.postprocess", s.elapsed()); }

        // Use the top box (single-person fixture). If none, skip pose stages.
        if boxes.is_empty() { return Ok(()); }
        let bbox = [boxes[0][0], boxes[0][1], boxes[0][2], boxes[0][3]];

        let s = Instant::now();
        let (center, scale0) = rtmpose::bbox_to_center_scale(bbox);
        let crop = affine_crop_bgr(&bgr, h, w, center, scale0);
        let rin = rtmpose::build_input(&crop);
        if time_it { t.record("rtmpose.preprocess", s.elapsed()); }

        let s = Instant::now();
        let (sx, sy) = rtmpose::run(rs, rin)?;
        if time_it { t.record("rtmpose.run", s.elapsed()); }

        let s = Instant::now();
        let (kps, scores) = rtmpose::decode_simcc(&sx, &sy, center, scale0);
        if time_it { t.record("rtmpose.postprocess", s.elapsed()); }

        let s = Instant::now();
        let _h36m = angles::coco17_to_h36m17(&kps, &scores);
        let _tilt = angles::head_lateral_tilt_2d(&kps, &scores);
        if time_it { t.record("angles", s.elapsed()); }

        if time_it { t.record("frame_total", f0.elapsed()); }
        Ok(())
    };

    eprintln!("[bench] warmup {warmup} frames...");
    for _ in 0..warmup { run_frame(&mut yolox_sess, &mut rtmpose_sess, &mut t, false)?; }
    // Discard any samples accidentally recorded during warmup.
    t = StageTimer::new();

    eprintln!("[bench] measuring {frames} frames...");
    let wall = Instant::now();
    for _ in 0..frames { run_frame(&mut yolox_sess, &mut rtmpose_sess, &mut t, true)?; }
    let wall_s = wall.elapsed().as_secs_f64();
    let fps = frames as f64 / wall_s;

    println!("\n=== Rust pose-bench (CoreML) ===");
    println!("{:<22} {:>9} {:>9}", "stage", "mean ms", "p95 ms");
    println!("{}", "-".repeat(44));
    let mut md = String::new();
    md.push_str("## rust (CoreML)\n\n");
    md.push_str(&format!("- Frames: **{frames}** (warmup {warmup}) · wall **{wall_s:.2}s** · **{fps:.1} fps**\n\n"));
    md.push_str("| stage | mean ms | p95 ms |\n|---|---:|---:|\n");
    for stage in STAGES {
        if let Some((mean, p95)) = t.stats(stage) {
            println!("{:<22} {:>9.3} {:>9.3}", stage, mean, p95);
            md.push_str(&format!("| {stage} | {mean:.3} | {p95:.3} |\n"));
        }
    }
    println!("\nwall {wall_s:.2}s  throughput {fps:.1} fps");
    md.push('\n');
    fs::create_dir_all("out")?;
    fs::write("out/bench_rust.md", md)?;
    eprintln!("[bench] wrote out/bench_rust.md");
    Ok(())
}
```

- [ ] **Step 2: Run it**

Run: `cd /Users/thatt/Dev/rust_project/pose-bench && cargo run --release --bin bench 2>&1 | tail -25`
Expected: a table with all 8 stages, non-zero `*.run` times, and `out/bench_rust.md` written.

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "feat: 8-stage Rust CoreML benchmark harness"
```

### Task 5.3: `profile_pose2d_breakdown.py` — the Python harness (main repo)

**Files:**
- Create: `/Users/thatt/Dev/ai_project/new-workout-ai/scripts/profile_pose2d_breakdown.py`

- [ ] **Step 1: Write the script**

```python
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
    "yolox.preprocess", "yolox.run", "yolox.postprocess",
    "rtmpose.preprocess", "rtmpose.run", "rtmpose.postprocess",
    "angles", "frame_total",
]


def p95(vals: list[float]) -> float:
    s = sorted(vals)
    return s[int(0.95 * (len(s) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    meta = json.loads(META.read_text())
    h, w = meta["h"], meta["w"]
    img = np.frombuffer(BIN.read_bytes(), dtype=np.uint8).reshape(h, w, 3).copy()  # BGR

    from analysis.angles import head_lateral_tilt_2d
    from pose2d import Pose2D
    from pose3d import coco17_to_h36m17

    pose = Pose2D(mode="balanced", accelerator="coreml")
    det = pose._body.det_model
    posem = pose._body.pose_model

    samples: dict[str, list[float]] = {k: [] for k in STAGES}

    def run_frame(record: bool) -> None:
        f0 = time.perf_counter()

        s = time.perf_counter()
        padded, ratio = det.preprocess(img)
        if record: samples["yolox.preprocess"].append(time.perf_counter() - s)

        s = time.perf_counter()
        det_out = det.inference(padded)  # native session.run
        if record: samples["yolox.run"].append(time.perf_counter() - s)

        s = time.perf_counter()
        boxes = det.postprocess(det_out[0], ratio)
        if record: samples["yolox.postprocess"].append(time.perf_counter() - s)

        bbox = boxes[0] if len(boxes) else [0, 0, w, h]

        s = time.perf_counter()
        resized, center, scale = posem.preprocess(img, bbox)
        if record: samples["rtmpose.preprocess"].append(time.perf_counter() - s)

        s = time.perf_counter()
        pose_out = posem.inference(resized)  # native session.run
        if record: samples["rtmpose.run"].append(time.perf_counter() - s)

        s = time.perf_counter()
        kpts, scores = posem.postprocess(pose_out, center, scale)
        if record: samples["rtmpose.postprocess"].append(time.perf_counter() - s)

        s = time.perf_counter()
        _ = coco17_to_h36m17(kpts[0], scores[0])
        _ = head_lateral_tilt_2d(kpts[0], scores[0])
        if record: samples["angles"].append(time.perf_counter() - s)

        if record: samples["frame_total"].append(time.perf_counter() - f0)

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

    print(f"\n=== Python Pose2D breakdown (balanced + CoreML) ===")
    print(f"{'stage':<22} {'mean ms':>9} {'p95 ms':>9}")
    print("-" * 44)
    md = ["## python (CoreML)\n",
          f"- Frames: **{args.frames}** (warmup {args.warmup}) · wall **{wall:.2f}s** · **{fps:.1f} fps**\n",
          "| stage | mean ms | p95 ms |\n|---|---:|---:|"]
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
```

- [ ] **Step 2: Run it**

Run: `cd /Users/thatt/Dev/ai_project/new-workout-ai && uv run python scripts/profile_pose2d_breakdown.py --frames 200 --warmup 20 --output /tmp/bench_python.md`
Expected: an 8-stage table with non-zero `*.run` times; `/tmp/bench_python.md` written. (200 frames keeps the smoke run quick; the real run uses 600.)

- [ ] **Step 3: Commit**

```bash
cd /Users/thatt/Dev/ai_project/new-workout-ai
git add scripts/profile_pose2d_breakdown.py
git commit -m "feat(bench): Python 8-stage Pose2D breakdown harness"
```

---

## Phase 6 — Comparison writeup

### Task 6.1: Run both at N=600 and write the comparison doc

**Files:**
- Create: `/Users/thatt/Dev/ai_project/new-workout-ai/docs/perf/2026-06-07-rust-vs-python-2d.md`

- [ ] **Step 1: Re-confirm the parity gate, then run both harnesses at full N**

```bash
# Gate (must pass before trusting numbers)
cd /Users/thatt/Dev/rust_project/pose-bench && cargo run --release --bin dump
cd /Users/thatt/Dev/ai_project/new-workout-ai && uv run python scripts/compare_pose_parity.py /Users/thatt/Dev/rust_project/pose-bench/out/rust_pose.json

# Rust bench
cd /Users/thatt/Dev/rust_project/pose-bench && FRAMES=600 WARMUP=30 cargo run --release --bin bench

# Python bench
cd /Users/thatt/Dev/ai_project/new-workout-ai && uv run python scripts/profile_pose2d_breakdown.py --frames 600 --warmup 30 --output /tmp/bench_python.md
```
Expected: `PARITY: PASS`, then two 8-stage tables. Record the environment: `rustc --version`, `cargo tree -p ort -i ort | head -1` (ort version), `uv run python -c "import onnxruntime, numpy, platform; print(onnxruntime.__version__, numpy.__version__, platform.platform())"`, and the chip via `sysctl -n machdep.cpu.brand_string`.

- [ ] **Step 2: Write the writeup**

Create `docs/perf/2026-06-07-rust-vs-python-2d.md` using this template, pasting the two tables and filling the per-stage ratio (`python_mean / rust_mean`) and the actual environment values:

```markdown
# Rust vs Python — 2D pose pipeline, per-stage (CoreML)

**Date:** 2026-06-07
**Fixture:** `data/neck_stretch_01_bgr.bin` (byte-identical input both sides)
**Frames:** 600 (warmup 30) · single person · CoreML EP, intra=2/inter=1

**Environment:** <chip> · macOS <ver> · Rust <ver> + ort 2.0.0-rc.12 (ONNX Runtime <ver>) · Python <ver> / onnxruntime 1.26.0 / numpy <ver>

## Correctness gate
PARITY: PASS — max position error <X> px, max score error <Y> (tol 2 px / 0.05) over <n> visible joints.

## Per-stage (mean ms)
| stage | python | rust | python/rust |
|---|---:|---:|---:|
| yolox.preprocess | | | |
| yolox.run | | | |
| yolox.postprocess | | | |
| rtmpose.preprocess | | | |
| rtmpose.run | | | |
| rtmpose.postprocess | | | |
| angles | | | |
| frame_total | | | |

(p95 table likewise from the two `*.md` outputs.)

## Reading the result
- **`*.run` stages** are expected to be ~equal — both call the same native ONNX
  Runtime + CoreML EP. Any gap here is scheduling noise, not language.
- **Glue stages** (`preprocess`/`postprocess`/`angles`) are where Rust can differ.
  Note: Rust preprocess is **scalar** vs OpenCV's **SIMD** resize/warpAffine, so a
  Rust loss there is expected and attributable (not a language verdict).
- **Bottom line:** <fill: total glue delta in ms and % of frame_total; restate the
  host-rewrite ceiling vs the model-compression direction>.

## Caveats
- 3D MotionBERT lift and the OpenCV GUI are excluded (visualization-only / display).
- Single fixture, single person; ANE timings reported as mean + p95.
```

- [ ] **Step 3: Commit**

```bash
cd /Users/thatt/Dev/ai_project/new-workout-ai
git add docs/perf/2026-06-07-rust-vs-python-2d.md
git commit -m "docs(perf): Rust vs Python per-stage 2D pose comparison"
```

- [ ] **Step 4: Commit the Rust crate's final state**

```bash
cd /Users/thatt/Dev/rust_project/pose-bench
git add -A && git commit -m "chore: final bench state" || echo "nothing to commit"
```

---

## Done criteria
- `cargo test` (Rust) passes all pure-logic unit tests.
- `PARITY: PASS` on the fixture (≤2 px / ≤0.05).
- Both harnesses emit the 8-stage table at N=600.
- `docs/perf/2026-06-07-rust-vs-python-2d.md` has both tables, per-stage ratios, the env block, and the conclusion.

## Notes for the executor
- **Do Phase 0 and Task 1.3 first and do not skip them** — they de-risk the two hardest unknowns (CoreML registration + the exact ort extract API). Everything else builds on them.
- If `ort` enum paths or `try_extract_tensor` differ in your resolved version, fix once in Task 1.3 and mirror the working form into Tasks 3.1 — the rest is pure Rust with no ort coupling.
- The Rust glue is deliberately scalar (no SIMD, no OpenCV). Keep it that way for the first pass; "Rust loses on preprocess because it's scalar vs OpenCV SIMD" is a legitimate finding to report, not a bug to hide.
