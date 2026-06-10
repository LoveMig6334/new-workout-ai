# Pose-Scoring Accuracy Evaluation — Design

**Date:** 2026-06-11
**Status:** approved

## Purpose

Determine whether the 2D-direct scoring pipeline is accurate enough to assign
the *right* score to a static image, across all six exercises and three quality
bands. No LLM, no TTS, no 3D rig — pose estimation + scoring logic only.

The validation set lives at `data/validation_set/<N>_cat_<M>/`:

- **N** = exercise (post) number, mapped directly to the scoring algorithm.
- **M** = quality band of the images in that folder.

| N | Exercise | Variants scored |
|---|----------|-----------------|
| 1 | neck_flexion_stretch | single |
| 2 | neck_stretch | Left + Right (max) |
| 3 | shoulder_stretch | Left + Right (max) |
| 4 | chest_shoulder_stretch | single |
| 5 | front_hand_stretch | Left + Right (max) |
| 6 | back_hand_stretch | Left + Right (max) |

Expected score band per M:

| M | Meaning | Expected score |
|---|---------|----------------|
| 100 | correct pose | 80–100 |
| 50 | partially correct | 30–70 |
| 0 | wrong pose | 0–20 |

## Per-image pipeline

```
img → Pose2D.infer → PoseFrame(kps_2d, scores)        # MotionBERT skipped
    → for each exercise variant: measure(frame, baseline=None)   # absolute-angle mode
    → precision score = 100 × (1 − mean_joint_severity)
    → image score = max over variants
    → record diagnostics: classified camera view, #valid keypoints (non-gating)
```

- **Severity** reuses the `rules_hold.score_frame` ramp: 0 within tolerance,
  ramping to 1.0 at 2× tolerance, then clamped. Averaged across the exercise's
  joints (one bad joint partially drags the score; it does not zero it). NaN /
  missing keypoint → severity 1.0 → that joint contributes 0.
- **`baseline=None`** — single images have no calibration phase, so targets are
  read as absolute angles, not deltas-from-neutral. Known limitation, flagged in
  the report; it is the only option for independent stills.
- **Camera view** is classified and recorded per image but does **not** gate or
  zero the score, so mis-view ↔ bad-score correlation stays visible.
- **Left/right**: for two-sided exercises, both variants are measured and the
  higher score is kept (a correct stretch on either side should score well).

## Deliverables

1. `src/evaluation/scoring_eval.py` — importable core. Pure given a `Pose2D`
   passed in (heavy model owned by the caller):
   - `EXERCISES_BY_FOLDER: dict[int, tuple[Exercise, ...]]`
   - `precision_score(target, measured) -> float`
   - `score_image(pose, img_bgr) -> ImageResult` (score, per-variant, view, n_valid)
   - `evaluate_folder(...)`, `evaluate_validation_set(root, pose) -> EvalSummary`
   - `expected_band(M) -> (lo, hi)`, `in_band(score, M) -> bool`
2. `notebooks/scoring_accuracy_eval.ipynb` — thin runner: builds `Pose2D` once,
   walks `data/validation_set`, renders the per-folder table + overall summary,
   writes per-image `results.csv` for drill-down.

## Report

Per-folder: avg score, expected band, **% of images in their expected band**
(band accuracy), min/max. Plus an overall band-accuracy number — the direct
answer to "is the pipeline accurate enough."
