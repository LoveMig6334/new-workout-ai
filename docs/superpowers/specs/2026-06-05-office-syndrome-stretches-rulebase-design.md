# Office-Syndrome Stretches — Rule Base for the Remaining 5 Exercises

**Date:** 2026-06-05
**Status:** Approved (design), pending implementation plan
**Builds on:** `docs/superpowers/specs/2026-05-22-office-syndrome-stretches-design.md` (the exercise-agnostic pipeline + `Exercise` protocol + `rules_hold` scorer that this spec plugs into).

## 1. Purpose

The office-syndrome design defined six stretch families. Only **neck stretch**
(left/right) is implemented. This spec defines the **rule base** — measurement +
target pose + Thai coaching strings — for the remaining five families:

1. **Shoulder stretch** (cross-body), left / right
2. **Chest & shoulder stretch** (chest opening / scapular retraction)
3. **Front-hand stretch** (forearm flexor), left / right
4. **Back-hand stretch** (forearm extensor), left / right
5. **Neck flexion stretch** (chin toward chest)

Registered as **8 exercise modules** (L/R where the movement is one-sided).

## 2. Hard constraints (carried from the user)

- **The pose model is not touched.** No retraining, no model swap, no change to
  `pose2d.py` inference. Measurements come only from the existing COCO-17 2D
  keypoints.
- **The neck-stretch rule is not touched.** `exercises/neck_stretch.py`, its
  targets, and its `head_lateral_tilt_2d` measure stay exactly as they are.
- **The generic scoring path is not touched.** `analysis/rules_hold.py`
  (`score_frame` / `score_hold`) and `analysis/phases.py` (`HoldFSM`) are already
  exercise-agnostic and need no changes — each new exercise is pure data + a pure
  `measure()`.
- **Targets are absolute** (not baseline-relative deltas), except the chest &
  shoulder stretch, which reuses the already-captured `BaselinePose.shoulder_width_px`
  because that is the only frontal signal available for chest opening. No new
  fields are added to `BaselinePose` and `calibration.py` is not modified.

## 3. Out of scope

- **Live-app routing.** `app.py`'s neck-stretch routine (the 4×25 s alternating
  hold loop) is left as-is. The new modules are registered in the `EXERCISES`
  dict and unit-tested, **ready to wire** into a routine later, but no routine
  rewiring happens here. This is what keeps the running demo unchanged.
- New camera-view classes, new FSM states, new renderer work, TTS changes.

## 4. Keypoint reality check (drives every decision below)

COCO-17 provides nose, eyes, ears, shoulders, elbows, wrists, hips, knees,
ankles — **no hand or finger keypoints.** Two consequences are baked into the
design rather than worked around:

- **Front-hand vs back-hand stretch are not distinguishable from pose.** Both are
  "arm extended straight, raised to ~shoulder height"; the flexor/extensor
  difference lives at the wrist/fingers, which we cannot see. They are therefore
  **separate modules with identical metrics**, differentiated only by
  `display_th` and the Thai `detail_th` coaching text. This is intentional and
  documented, not an oversight.
- **Chest opening has only a weak frontal signal.** With the hands clasped behind
  the back the elbows occlude; the one usable frontal cue is that scapular
  retraction slightly widens apparent shoulder width. We use
  `shoulder_protraction_ratio_2d` (ratio > 1 = retraction) and accept it as a
  coarse check.

## 5. New measurement helpers (`analysis/angles.py`)

Three new pure functions, following the exact shape of the existing cookbook
(pure, NaN-gated on the keypoints they read, `side ∈ {"left","right","auto"}`,
mirror-safe because they key off the body's own keypoints). Existing index
constants (`L_SHOULDER=5, R_SHOULDER=6, L_ELBOW=7, R_ELBOW=8, L_WRIST=9,
R_WRIST=10`) and `angle_between_3_points` are reused.

### 5.1 `cross_body_adduction_2d(kps_2d, scores, side, score_threshold=0.3)`

Angle at the **active** shoulder between the vector to the **opposite** shoulder
and the vector to the **active** elbow:
`angle_between_3_points(opposite_shoulder, active_shoulder, active_elbow)`.

- Arm pulled across the chest toward the opposite shoulder → vectors align → ~0–20°.
- Arm hanging at the side → ~90°. Arm abducted to the same side → ~180°.

So **small angle = good cross-body stretch.** `side="left"` means the left arm is
the one being stretched (active = L_shoulder/L_elbow, opposite = R_shoulder).
NaN if the active shoulder, active elbow, or opposite shoulder is below threshold,
or any two are coincident.

### 5.2 `elbow_extension_2d(kps_2d, scores, side, score_threshold=0.3)`

`angle_between_3_points(shoulder, elbow, wrist)` on the chosen side. ~180° = arm
straight (extended); smaller = bent. NaN if shoulder/elbow/wrist below threshold
or coincident. `side="auto"` picks the higher-confidence arm.

### 5.3 `arm_elevation_2d(kps_2d, scores, side, score_threshold=0.3)`

Angle of the upper-arm vector (shoulder→elbow) from **downward image-vertical
`(0, +1)`**: 0° = arm hanging down, 90° = raised to horizontal, 180° = straight
overhead. Magnitude-based (mirror-safe). NaN if shoulder/elbow below threshold or
coincident. `side="auto"` picks the higher-confidence arm.

`neck_flexion_2d` and `shoulder_protraction_ratio_2d` already exist and are reused
unchanged.

## 6. The 8 exercise modules

Each module mirrors `neck_stretch.py`: `name`, `display_th`, `target: TargetPose`
(joint targets + tolerances + Thai `detail_th` + `valid_views`),
`prompt: PromptTemplate` (the shared generic `_LIVE_TH` / `_SUMMARY_TH` templates,
which are already exercise-agnostic), and `measure(frame, baseline=None) ->
dict[str, float]`. Values are reported in **degrees** except the protraction ratio,
which is a unitless ratio (the generic `score_frame` compares
`measured` vs `target_deg` within `tolerance_deg` without caring about units —
the field name is historical).

| Module(s) | Metric → joint name | Target / tolerance | valid_views | Notes |
|---|---|---|---|---|
| `shoulder_stretch_left`, `shoulder_stretch_right` | `cross_body_adduction` | target **20°**, tol **20°** (in-target ≤ 40°) | FRONT, ¾ | one joint; `side` = the stretched arm |
| `chest_shoulder_stretch` | `shoulder_protraction_ratio` | target **1.12**, tol **0.06** (in-target ≥ ~1.06) | FRONT | symmetric; needs `baseline.shoulder_width_px`; weak signal (§4) |
| `front_hand_stretch_left`, `front_hand_stretch_right` | `elbow_extension` **and** `arm_elevation` | elbow **165°** tol **20°**; elevation **90°** tol **25°** | FRONT, ¾ | two joints (both must pass) |
| `back_hand_stretch_left`, `back_hand_stretch_right` | `elbow_extension` **and** `arm_elevation` | same as front-hand | FRONT, ¾ | identical metric to front-hand; differs only in Thai text (§4) |
| `neck_flexion_stretch` | `neck_flexion` | target **35°** flexion, tol **15°** (in-target ≥ ~20°) | ¾, SIDE | symmetric; front view collapses the ear-shoulder signal → "rotate camera" coaching, same as CVA |

`hold_seconds` defaults to **25 s** to match the neck-stretch set length (the
running demo uses fixed 25 s holds). `side` on `TargetPose` is `"left"`/`"right"`
for the one-sided modules, `None` for chest & shoulder and neck flexion.

### 6.1 `measure()` contract per module

- **Shoulder stretch:** `{"cross_body_adduction": cross_body_adduction_2d(kps, scores, side)}`.
- **Chest & shoulder:** `{"shoulder_protraction_ratio":
  shoulder_protraction_ratio_2d(kps, scores, baseline_width_px=baseline.shoulder_width_px)}`
  when `baseline` is provided; returns NaN (→ out-of-target) when `baseline is
  None`, since the ratio is undefined without a neutral width.
- **Front/back-hand:** `{"elbow_extension": elbow_extension_2d(...),
  "arm_elevation": arm_elevation_2d(...)}` on the module's side.
- **Neck flexion:** `{"neck_flexion": neck_flexion_2d(kps, scores, side="auto")}`.

All measures are pure functions of one `PoseFrame` and stay NaN-preserving (NaN
propagates to `score_frame`, which treats it as out-of-target severity 1.0 — the
existing behavior).

## 7. Thai strings (draft; refined during implementation, tone matched to existing)

| Module | `display_th` |
|---|---|
| shoulder_stretch_left / right | ยืดไหล่ด้านซ้าย / ยืดไหล่ด้านขวา |
| chest_shoulder_stretch | ยืดอกและไหล่ |
| front_hand_stretch_left / right | ยืดข้อมือด้านหน้า (ซ้าย/ขวา) |
| back_hand_stretch_left / right | ยืดข้อมือด้านหลัง (ซ้าย/ขวา) |
| neck_flexion_stretch | ก้มคอไปด้านหน้า |

`detail_th` per joint is a short, polite corrective nudge (e.g. shoulder stretch:
"ดึงแขนเข้าหาลำตัวให้มากขึ้นอีกนิด"; elbow_extension: "เหยียดแขนให้ตรงขึ้น";
arm_elevation: "ยกแขนขึ้นมาระดับไหล่"; neck_flexion: "ก้มคางลงหาอกอีกนิด"),
matching the existing neck-stretch wording.

## 8. Registry

`exercises/__init__.py` registers all eight new entries alongside the two existing
neck-stretch entries, keyed by `name`:

```python
EXERCISES = {
    "neck_stretch_left": NeckStretchLeft(),       # unchanged
    "neck_stretch_right": NeckStretchRight(),     # unchanged
    "shoulder_stretch_left": ShoulderStretchLeft(),
    "shoulder_stretch_right": ShoulderStretchRight(),
    "chest_shoulder_stretch": ChestShoulderStretch(),
    "front_hand_stretch_left": FrontHandStretchLeft(),
    "front_hand_stretch_right": FrontHandStretchRight(),
    "back_hand_stretch_left": BackHandStretchLeft(),
    "back_hand_stretch_right": BackHandStretchRight(),
    "neck_flexion_stretch": NeckFlexionStretch(),
}
```

## 9. Files

- **Modify:** `src/analysis/angles.py` (+3 helpers), `src/exercises/__init__.py`
  (register 8).
- **Create:** `src/exercises/shoulder_stretch.py`, `chest_shoulder_stretch.py`,
  `front_hand_stretch.py`, `back_hand_stretch.py`, `neck_flexion_stretch.py`.
- **Tests:** new helper tests in `tests/pipeline/test_angles.py`; per-exercise
  `measure` + target-shape tests and an updated registry test under
  `tests/office_syndrome/` (e.g. `test_shoulder_stretch.py`,
  `test_chest_shoulder_stretch.py`, `test_hand_stretches.py`,
  `test_neck_flexion_stretch.py`).

## 10. Testing strategy

TDD throughout — every helper and every `measure()` is a pure function with no
model dependency, so all tests are fast (no `_smoke` weights).

- **Helper tests:** construct synthetic `(17, 2)` keypoint arrays for the known
  geometry (arm hanging → `arm_elevation_2d` ≈ 0; arm horizontal → ≈ 90°; straight
  arm → `elbow_extension_2d` ≈ 180°; arm across chest → `cross_body_adduction_2d`
  small) and assert the angle within a degree or two. Assert NaN gating when a
  required keypoint score is below threshold. Assert mirror-invariance where
  claimed (flip x, sign/magnitude preserved).
- **Exercise tests:** assert `target.joints` names match the dict `measure()`
  returns; feed a synthetic in-target pose and an out-of-target pose through
  `score_frame(exercise.target, exercise.measure(frame))` and check
  `in_target` flips. For chest & shoulder, test both the baseline-present and
  `baseline=None` (→ NaN/out-of-target) paths.
- **Registry test:** all 10 keys present; every value satisfies the `Exercise`
  protocol (has `name`, `display_th`, `target`, `prompt`, `measure`).

## 11. Acceptance criteria

- 8 new modules registered; `from exercises import EXERCISES` exposes all 10.
- `analysis/angles.py` gains exactly the 3 documented helpers; no existing function
  is modified.
- `neck_stretch.py`, `rules_hold.py`, `phases.py`, `calibration.py`, `app.py`,
  and `pose2d.py` are unchanged (diff touches only `angles.py`, the new exercise
  files, `exercises/__init__.py`, and tests).
- Full suite green; new tests are pure-logic (fast, no model weights).
