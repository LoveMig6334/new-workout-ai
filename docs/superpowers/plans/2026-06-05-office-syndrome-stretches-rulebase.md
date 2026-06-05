# Office-Syndrome Stretches Rule Base — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the rule base (measurement + target pose + Thai strings) for the five remaining office-syndrome stretch families as 8 registered, unit-tested `Exercise` modules.

**Architecture:** Three new pure 2D angle helpers in `analysis/angles.py` feed eight new `exercises/*.py` modules that mirror the existing `neck_stretch.py` shape (data + a pure `measure()`). The generic `rules_hold.score_frame` and `HoldFSM` are reused unchanged; the pose model, `neck_stretch.py`, `calibration.py`, and `app.py` are untouched.

**Tech Stack:** Python 3.12, `uv`, numpy, pytest. All new code is pure-logic (no model weights) so every test is fast.

**Spec:** `docs/superpowers/specs/2026-06-05-office-syndrome-stretches-rulebase-design.md`

---

## Conventions used throughout

- Always run Python via `uv run`.
- Keypoints are COCO-17. Index constants already exist at the top of `analysis/angles.py`: `L_SHOULDER=5, R_SHOULDER=6, L_ELBOW=7, R_ELBOW=8, L_WRIST=9, R_WRIST=10`. Import them where needed.
- New helpers follow the existing cookbook shape: pure, NaN-gated on the keypoints they read, `side ∈ {"left","right","auto"}`, mirror-safe (key off the body's own keypoints).
- New exercise modules mirror `src/exercises/neck_stretch.py` exactly (a `class` with `name`, `display_th`, `target`, `prompt`, `measure`).
- Tests for helpers go in `tests/pipeline/test_angles.py`; tests for exercises go under `tests/office_syndrome/`. Imports use `from analysis.angles import ...` and `from exercises.<mod> import ...` (pytest `pythonpath` includes `src`).
- Commit after every task with the message shown in its final step.
- Run the full suite (`uv run pytest`) green before the final commit of each task.

---

## File structure

```
src/
  analysis/
    angles.py                 # MODIFY: +3 helpers (cross_body_adduction_2d, elbow_extension_2d, arm_elevation_2d)
  exercises/
    _prompts.py               # NEW: shared generic Thai LIVE/SUMMARY templates for the new modules
    shoulder_stretch.py       # NEW: ShoulderStretchLeft / ShoulderStretchRight
    chest_shoulder_stretch.py # NEW: ChestShoulderStretch
    front_hand_stretch.py     # NEW: FrontHandStretchLeft / FrontHandStretchRight
    back_hand_stretch.py      # NEW: BackHandStretchLeft / BackHandStretchRight
    neck_flexion_stretch.py   # NEW: NeckFlexionStretch
    __init__.py               # MODIFY: register the 8 new exercises
tests/
  pipeline/
    test_angles.py            # MODIFY: append helper tests
  office_syndrome/
    test_shoulder_stretch.py        # NEW
    test_chest_shoulder_stretch.py  # NEW
    test_hand_stretches.py          # NEW (front + back share metric)
    test_neck_flexion_stretch.py    # NEW
    test_exercises_registry.py      # MODIFY: assert the 8 new keys present
```

**Independence:** Phase 1 (helpers) feeds Phase 2 (exercises). Within Phase 2, Task 4 (shared prompts) precedes the exercise modules; Tasks 5–9 are independent of each other. Phase 3 (registry) comes last.

---

## Phase 1 — New angle helpers (pure, TDD)

### Task 1: `cross_body_adduction_2d`

**Files:**
- Modify: `src/analysis/angles.py` (append at end of file)
- Test: `tests/pipeline/test_angles.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/pipeline/test_angles.py`:
```python
import math

from analysis.angles import cross_body_adduction_2d


def _arm_kps(l_sh, r_sh, l_el):
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[5] = l_sh   # L_shoulder
    kps[6] = r_sh   # R_shoulder
    kps[7] = l_el   # L_elbow
    scores = np.ones(17, dtype=np.float32)
    return kps, scores


def test_cross_body_adduction_small_when_arm_across_chest():
    # left arm pulled horizontally toward the right shoulder -> ~0 deg
    kps, scores = _arm_kps((100.0, 200.0), (200.0, 200.0), (180.0, 200.0))
    assert cross_body_adduction_2d(kps, scores, side="left") < 15.0


def test_cross_body_adduction_ninety_when_arm_hanging():
    # left arm hanging straight down -> ~90 deg from the shoulder line
    kps, scores = _arm_kps((100.0, 200.0), (200.0, 200.0), (100.0, 300.0))
    assert abs(cross_body_adduction_2d(kps, scores, side="left") - 90.0) < 5.0


def test_cross_body_adduction_nan_when_elbow_low_confidence():
    kps, scores = _arm_kps((100.0, 200.0), (200.0, 200.0), (180.0, 200.0))
    scores[7] = 0.05  # L_elbow below threshold
    assert math.isnan(cross_body_adduction_2d(kps, scores, side="left"))
```
(`np` is already imported at the top of `test_angles.py`; the `import math` line is harmless if duplicated — if a linter complains, drop it and rely on the existing import.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/pipeline/test_angles.py -k cross_body -v`
Expected: FAIL with `ImportError: cannot import name 'cross_body_adduction_2d'`

- [ ] **Step 3: Implement the helper**

Append to `src/analysis/angles.py`:
```python
def cross_body_adduction_2d(
    kps_2d: np.ndarray,
    scores: np.ndarray | None = None,
    side: str = "left",
    score_threshold: float = 0.3,
) -> float:
    """Cross-body shoulder-stretch metric, in degrees.

    Angle at the ACTIVE shoulder between the vector to the OPPOSITE shoulder and
    the vector to the active elbow. Arm pulled across the chest toward the
    opposite shoulder -> the two vectors align -> ~0 deg. Arm hanging at the side
    -> ~90 deg. So a SMALL angle means a good cross-body stretch.

    `side` selects the arm being stretched ("left" => active L_shoulder/L_elbow,
    opposite R_shoulder). Mirror-safe (uses the body's own shoulder vector).
    NaN if the active shoulder, active elbow, or opposite shoulder is below
    `score_threshold`, or any required pair is coincident.
    """
    if side == "left":
        active_sh, active_el, opp_sh = L_SHOULDER, L_ELBOW, R_SHOULDER
    elif side == "right":
        active_sh, active_el, opp_sh = R_SHOULDER, R_ELBOW, L_SHOULDER
    else:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    if scores is not None and (
        scores[active_sh] < score_threshold
        or scores[active_el] < score_threshold
        or scores[opp_sh] < score_threshold
    ):
        return float("nan")

    vertex = kps_2d[active_sh]
    to_opp = kps_2d[opp_sh] - vertex
    to_elbow = kps_2d[active_el] - vertex
    if np.linalg.norm(to_opp) < 1e-6 or np.linalg.norm(to_elbow) < 1e-6:
        return float("nan")
    return angle_between_3_points(kps_2d[opp_sh], vertex, kps_2d[active_el])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/pipeline/test_angles.py -k cross_body -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/analysis/angles.py tests/pipeline/test_angles.py
git commit -m "feat(angles): cross_body_adduction_2d for shoulder stretch"
```

---

### Task 2: `elbow_extension_2d`

**Files:**
- Modify: `src/analysis/angles.py` (append)
- Test: `tests/pipeline/test_angles.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/pipeline/test_angles.py`:
```python
from analysis.angles import elbow_extension_2d


def _one_arm_kps(sh, el, wr, side="left"):
    kps = np.zeros((17, 2), dtype=np.float32)
    if side == "left":
        kps[5], kps[7], kps[9] = sh, el, wr   # L_shoulder, L_elbow, L_wrist
    else:
        kps[6], kps[8], kps[10] = sh, el, wr  # R_shoulder, R_elbow, R_wrist
    scores = np.ones(17, dtype=np.float32)
    return kps, scores


def test_elbow_extension_straight_arm_is_180():
    kps, scores = _one_arm_kps((100.0, 100.0), (100.0, 200.0), (100.0, 300.0))
    assert abs(elbow_extension_2d(kps, scores, side="left") - 180.0) < 3.0


def test_elbow_extension_bent_arm_is_90():
    kps, scores = _one_arm_kps((100.0, 100.0), (100.0, 200.0), (200.0, 200.0))
    assert abs(elbow_extension_2d(kps, scores, side="left") - 90.0) < 5.0


def test_elbow_extension_nan_when_wrist_low_confidence():
    kps, scores = _one_arm_kps((100.0, 100.0), (100.0, 200.0), (100.0, 300.0))
    scores[9] = 0.05  # L_wrist below threshold
    assert math.isnan(elbow_extension_2d(kps, scores, side="left"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/pipeline/test_angles.py -k elbow_extension -v`
Expected: FAIL with `ImportError: cannot import name 'elbow_extension_2d'`

- [ ] **Step 3: Implement the helper**

Append to `src/analysis/angles.py`:
```python
def elbow_extension_2d(
    kps_2d: np.ndarray,
    scores: np.ndarray | None = None,
    side: str = "auto",
    score_threshold: float = 0.3,
) -> float:
    """Elbow angle in degrees: angle_between_3_points(shoulder, elbow, wrist).

    ~180 deg = arm fully extended (straight); smaller = bent. `side="auto"` picks
    the arm whose shoulder+elbow+wrist have the higher minimum confidence. NaN if
    no usable side or the chosen joints are coincident.
    """
    candidates: list[tuple[int, int, int]] = []
    if side in ("left", "auto"):
        candidates.append((L_SHOULDER, L_ELBOW, L_WRIST))
    if side in ("right", "auto"):
        candidates.append((R_SHOULDER, R_ELBOW, R_WRIST))
    if not candidates:
        raise ValueError(f"side must be 'left', 'right', or 'auto', got {side!r}")

    usable: list[tuple[tuple[int, int, int], float]] = []
    for sh_i, el_i, wr_i in candidates:
        if scores is not None and (
            scores[sh_i] < score_threshold
            or scores[el_i] < score_threshold
            or scores[wr_i] < score_threshold
        ):
            continue
        s = (
            float(min(scores[sh_i], scores[el_i], scores[wr_i]))
            if scores is not None
            else 1.0
        )
        usable.append(((sh_i, el_i, wr_i), s))
    if not usable:
        return float("nan")
    (sh_i, el_i, wr_i), _ = max(usable, key=lambda t: t[1])
    if (
        np.linalg.norm(kps_2d[sh_i] - kps_2d[el_i]) < 1e-6
        or np.linalg.norm(kps_2d[wr_i] - kps_2d[el_i]) < 1e-6
    ):
        return float("nan")
    return angle_between_3_points(kps_2d[sh_i], kps_2d[el_i], kps_2d[wr_i])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/pipeline/test_angles.py -k elbow_extension -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/analysis/angles.py tests/pipeline/test_angles.py
git commit -m "feat(angles): elbow_extension_2d for hand stretches"
```

---

### Task 3: `arm_elevation_2d`

**Files:**
- Modify: `src/analysis/angles.py` (append)
- Test: `tests/pipeline/test_angles.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/pipeline/test_angles.py` (reuses `_one_arm_kps` from Task 2):
```python
from analysis.angles import arm_elevation_2d


def test_arm_elevation_hanging_is_zero():
    # elbow directly below shoulder -> 0 deg
    kps, scores = _one_arm_kps((100.0, 100.0), (100.0, 200.0), (100.0, 300.0))
    assert arm_elevation_2d(kps, scores, side="left") < 5.0


def test_arm_elevation_horizontal_is_ninety():
    # elbow horizontal from shoulder -> 90 deg
    kps, scores = _one_arm_kps((100.0, 100.0), (200.0, 100.0), (300.0, 100.0))
    assert abs(arm_elevation_2d(kps, scores, side="left") - 90.0) < 5.0


def test_arm_elevation_mirror_invariant_magnitude():
    # mirroring x keeps the elevation magnitude the same
    kps, scores = _one_arm_kps((100.0, 100.0), (200.0, 100.0), (300.0, 100.0))
    left = arm_elevation_2d(kps, scores, side="left")
    kps_m = kps.copy()
    kps_m[:, 0] = 400.0 - kps_m[:, 0]
    assert abs(arm_elevation_2d(kps_m, scores, side="left") - left) < 1.0


def test_arm_elevation_nan_when_elbow_low_confidence():
    kps, scores = _one_arm_kps((100.0, 100.0), (200.0, 100.0), (300.0, 100.0))
    scores[7] = 0.05  # L_elbow below threshold
    assert math.isnan(arm_elevation_2d(kps, scores, side="left"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/pipeline/test_angles.py -k arm_elevation -v`
Expected: FAIL with `ImportError: cannot import name 'arm_elevation_2d'`

- [ ] **Step 3: Implement the helper**

Append to `src/analysis/angles.py`:
```python
def arm_elevation_2d(
    kps_2d: np.ndarray,
    scores: np.ndarray | None = None,
    side: str = "auto",
    score_threshold: float = 0.3,
) -> float:
    """Upper-arm elevation in degrees: angle of (shoulder->elbow) from downward
    image-vertical (0, +1). 0 deg = arm hanging down, 90 deg = raised to
    horizontal, 180 deg = straight overhead. Magnitude-based (mirror-safe).

    `side="auto"` picks the arm with the higher minimum shoulder+elbow
    confidence. NaN if no usable side or the upper arm is collapsed.
    """
    candidates: list[tuple[int, int]] = []
    if side in ("left", "auto"):
        candidates.append((L_SHOULDER, L_ELBOW))
    if side in ("right", "auto"):
        candidates.append((R_SHOULDER, R_ELBOW))
    if not candidates:
        raise ValueError(f"side must be 'left', 'right', or 'auto', got {side!r}")

    usable: list[tuple[tuple[int, int], float]] = []
    for sh_i, el_i in candidates:
        if scores is not None and (
            scores[sh_i] < score_threshold or scores[el_i] < score_threshold
        ):
            continue
        s = float(min(scores[sh_i], scores[el_i])) if scores is not None else 1.0
        usable.append(((sh_i, el_i), s))
    if not usable:
        return float("nan")
    (sh_i, el_i), _ = max(usable, key=lambda t: t[1])

    upper = kps_2d[el_i] - kps_2d[sh_i]
    norm = float(np.linalg.norm(upper))
    if norm < 1e-6:
        return float("nan")
    down = np.array([0.0, 1.0], dtype=np.float32)
    cos = float(np.dot(upper, down) / norm)
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/pipeline/test_angles.py -k arm_elevation -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/analysis/angles.py tests/pipeline/test_angles.py
git commit -m "feat(angles): arm_elevation_2d for hand stretches"
```

---

## Phase 2 — Exercise modules (TDD)

### Task 4: Shared Thai prompt templates

**Files:**
- Create: `src/exercises/_prompts.py`

The new modules reuse one pair of generic Thai templates (identical in form to the private copy in `neck_stretch.py`, which we are not touching). Putting them in one module keeps the five new files DRY.

- [ ] **Step 1: Create the shared templates module**

Create `src/exercises/_prompts.py`:
```python
"""Generic Thai LIVE/SUMMARY prompt templates shared by the office-syndrome
stretch modules. Exercise-agnostic: rendered with LiveSnapshot / HoldAnalysis
fields by the LLM prompt builders. `neck_stretch.py` keeps its own equivalent
copy and is intentionally left untouched."""

LIVE_TH = (
    "ผู้ใช้กำลังทำท่า {exercise_th} (สถานะ: {state}, ความคืบหน้า {progress_pct}%) "
    "ข้อสังเกตล่าสุด: {violations} "
    "ให้คำแนะนำสั้น ๆ 1 ประโยคเป็นภาษาไทยเพื่อช่วยให้ผู้ใช้ปรับท่าให้ถูกต้อง"
)

SUMMARY_TH = (
    "ผลการทำท่า {exercise_th}: คะแนนรวม {score}/100\n"
    "  ระยะเวลา: {duration}/50\n"
    "  ความแม่นยำ: {precision}/30\n"
    "  ความนิ่ง: {stability}/20\n"
    "ข้อสังเกต: {violations}\n"
    "ช่วยสรุปสั้น ๆ เป็นภาษาไทยว่าทำดีตรงไหน ควรปรับตรงไหน"
)
```

- [ ] **Step 2: Verify it imports**

Run: `uv run python -c "from exercises._prompts import LIVE_TH, SUMMARY_TH; print(bool(LIVE_TH), bool(SUMMARY_TH))"`
Expected: `True True`

- [ ] **Step 3: Commit**

```bash
git add src/exercises/_prompts.py
git commit -m "feat(exercises): shared Thai prompt templates for new stretches"
```

---

### Task 5: Shoulder stretch (left / right)

**Files:**
- Create: `src/exercises/shoulder_stretch.py`
- Test: `tests/office_syndrome/test_shoulder_stretch.py`

- [ ] **Step 1: Write the failing test**

Create `tests/office_syndrome/test_shoulder_stretch.py`:
```python
import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from exercises.shoulder_stretch import ShoulderStretchLeft, ShoulderStretchRight


def _frame(l_sh, r_sh, l_el, r_el):
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[5], kps[6], kps[7], kps[8] = l_sh, r_sh, l_el, r_el
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0, keypoints_2d=kps, scores=scores,
        frame_shape=(720, 1280), keypoints_3d=None,
    )


def test_metadata():
    ex = ShoulderStretchLeft()
    assert ex.name == "shoulder_stretch_left"
    assert ex.target.side == "left"
    assert ex.target.hold_seconds == 25.0
    assert [j.name for j in ex.target.joints] == ["cross_body_adduction"]
    assert CameraView.SIDE not in ex.target.valid_views


def test_measure_returns_declared_joint():
    ex = ShoulderStretchLeft()
    f = _frame((100.0, 200.0), (200.0, 200.0), (180.0, 200.0), (200.0, 300.0))
    assert set(ex.measure(f).keys()) == {"cross_body_adduction"}


def test_in_target_when_left_arm_across_chest():
    ex = ShoulderStretchLeft()
    # L_elbow pulled horizontally toward R shoulder -> small adduction angle
    f = _frame((100.0, 200.0), (200.0, 200.0), (180.0, 200.0), (200.0, 300.0))
    in_target, _ = score_frame(ex.target, ex.measure(f))
    assert in_target is True


def test_out_of_target_when_left_arm_hanging():
    ex = ShoulderStretchLeft()
    f = _frame((100.0, 200.0), (200.0, 200.0), (100.0, 300.0), (200.0, 300.0))
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert violations[0].name == "cross_body_adduction"


def test_right_side_uses_right_arm():
    ex = ShoulderStretchRight()
    assert ex.name == "shoulder_stretch_right"
    assert ex.target.side == "right"
    # R_elbow pulled toward L shoulder -> in target
    f = _frame((100.0, 200.0), (200.0, 200.0), (100.0, 300.0), (120.0, 200.0))
    in_target, _ = score_frame(ex.target, ex.measure(f))
    assert in_target is True
```
(`RuleViolation` is defined in `analysis/types.py` with fields `name`, `severity`, `detail_th` — assert on `.name`, which holds the joint name.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/office_syndrome/test_shoulder_stretch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'exercises.shoulder_stretch'`

- [ ] **Step 3: Implement the module**

Create `src/exercises/shoulder_stretch.py`:
```python
from typing import Optional

from analysis.angles import cross_body_adduction_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Small adduction angle = arm pulled well across the chest. Target 20 deg with a
# 20 deg tolerance => in-target whenever the angle is <= 40 deg.
_ADDUCTION_TARGET_DEG = 20.0
_ADDUCTION_TOLERANCE_DEG = 20.0
_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)
# Cross-body adduction reads off the shoulder line; side view collapses it.
_VALID_VIEWS = (CameraView.FRONT, CameraView.THREE_QUARTER)


def _measure(frame: PoseFrame, side: str) -> dict[str, float]:
    return {
        "cross_body_adduction": cross_body_adduction_2d(
            frame.keypoints_2d, frame.scores, side=side
        )
    }


class ShoulderStretchLeft:
    name = "shoulder_stretch_left"
    display_th = "ยืดไหล่ด้านซ้าย"
    target = TargetPose(
        joints=(
            JointTarget(
                name="cross_body_adduction",
                target_deg=_ADDUCTION_TARGET_DEG,
                tolerance_deg=_ADDUCTION_TOLERANCE_DEG,
                detail_th="ดึงแขนซ้ายเข้าหาลำตัวให้มากขึ้นอีกนิด",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure(frame, "left")


class ShoulderStretchRight:
    name = "shoulder_stretch_right"
    display_th = "ยืดไหล่ด้านขวา"
    target = TargetPose(
        joints=(
            JointTarget(
                name="cross_body_adduction",
                target_deg=_ADDUCTION_TARGET_DEG,
                tolerance_deg=_ADDUCTION_TOLERANCE_DEG,
                detail_th="ดึงแขนขวาเข้าหาลำตัวให้มากขึ้นอีกนิด",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure(frame, "right")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/office_syndrome/test_shoulder_stretch.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/exercises/shoulder_stretch.py tests/office_syndrome/test_shoulder_stretch.py
git commit -m "feat(exercises): shoulder cross-body stretch (left/right)"
```

---

### Task 6: Chest & shoulder stretch

**Files:**
- Create: `src/exercises/chest_shoulder_stretch.py`
- Test: `tests/office_syndrome/test_chest_shoulder_stretch.py`

- [ ] **Step 1: Write the failing test**

Create `tests/office_syndrome/test_chest_shoulder_stretch.py`:
```python
import math
import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises.chest_shoulder_stretch import ChestShoulderStretch


def _frame(shoulder_width_px):
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[5] = (200.0 - shoulder_width_px / 2.0, 200.0)  # L_shoulder
    kps[6] = (200.0 + shoulder_width_px / 2.0, 200.0)  # R_shoulder
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0, keypoints_2d=kps, scores=scores,
        frame_shape=(720, 1280), keypoints_3d=None,
    )


def _baseline(width_px):
    return BaselinePose(
        shoulder_width_px=width_px,
        head_lateral_tilt_deg=0.0,
        shoulder_y_delta_norm=0.0,
        sample_count=10,
        captured_ts=0.0,
    )


def test_metadata():
    ex = ChestShoulderStretch()
    assert ex.name == "chest_shoulder_stretch"
    assert ex.target.side is None
    assert [j.name for j in ex.target.joints] == ["shoulder_protraction_ratio"]
    assert CameraView.FRONT in ex.target.valid_views


def test_in_target_when_shoulders_widen_vs_baseline():
    ex = ChestShoulderStretch()
    # current width 112 vs baseline 100 -> ratio 1.12, in target
    f = _frame(112.0)
    in_target, _ = score_frame(ex.target, ex.measure(f, _baseline(100.0)))
    assert in_target is True


def test_out_of_target_when_shoulders_narrow():
    ex = ChestShoulderStretch()
    # current width 90 vs baseline 100 -> ratio 0.9, out of target
    f = _frame(90.0)
    in_target, _ = score_frame(ex.target, ex.measure(f, _baseline(100.0)))
    assert in_target is False


def test_nan_and_out_of_target_when_no_baseline():
    ex = ChestShoulderStretch()
    f = _frame(112.0)
    measured = ex.measure(f, None)
    assert math.isnan(measured["shoulder_protraction_ratio"])
    in_target, _ = score_frame(ex.target, measured)
    assert in_target is False
```
(`BaselinePose` is a frozen dataclass in `src/calibration.py` with exactly these required fields: `shoulder_width_px`, `head_lateral_tilt_deg`, `shoulder_y_delta_norm`, `sample_count` (int), `captured_ts`. All five must be passed.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/office_syndrome/test_chest_shoulder_stretch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'exercises.chest_shoulder_stretch'`

- [ ] **Step 3: Implement the module**

Create `src/exercises/chest_shoulder_stretch.py`:
```python
from typing import Optional

from analysis.angles import shoulder_protraction_ratio_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Chest opening / scapular retraction widens apparent shoulder width from a
# frontal camera, so the ratio (current width / baseline width) rises above 1.
# Target 1.12 with 0.06 tolerance => in-target when ratio >= ~1.06. This is a
# coarse signal (the only frontal cue COCO-17 offers for chest opening); the
# value is a unitless ratio carried in the generic `target_deg` field.
_RATIO_TARGET = 1.12
_RATIO_TOLERANCE = 0.06
_HOLD_SECONDS = 25.0


class ChestShoulderStretch:
    name = "chest_shoulder_stretch"
    display_th = "ยืดอกและไหล่"
    target = TargetPose(
        joints=(
            JointTarget(
                name="shoulder_protraction_ratio",
                target_deg=_RATIO_TARGET,
                tolerance_deg=_RATIO_TOLERANCE,
                detail_th="เปิดอกและดึงไหล่ไปด้านหลังให้มากขึ้น",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side=None,
        valid_views=(CameraView.FRONT,),
    )
    prompt = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        width = baseline.shoulder_width_px if baseline is not None else 0.0
        return {
            "shoulder_protraction_ratio": shoulder_protraction_ratio_2d(
                frame.keypoints_2d, frame.scores, baseline_width_px=width
            )
        }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/office_syndrome/test_chest_shoulder_stretch.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/exercises/chest_shoulder_stretch.py tests/office_syndrome/test_chest_shoulder_stretch.py
git commit -m "feat(exercises): chest & shoulder stretch"
```

---

### Task 7: Front-hand & back-hand stretch (left / right)

Both families share the same measurable arm geometry (straight arm raised to ~horizontal); they differ only in Thai display + hint text. Build them together so the shared metric is defined once.

**Files:**
- Create: `src/exercises/front_hand_stretch.py`
- Create: `src/exercises/back_hand_stretch.py`
- Test: `tests/office_syndrome/test_hand_stretches.py`

- [ ] **Step 1: Write the failing test**

Create `tests/office_syndrome/test_hand_stretches.py`:
```python
import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from exercises.front_hand_stretch import FrontHandStretchLeft, FrontHandStretchRight
from exercises.back_hand_stretch import BackHandStretchLeft, BackHandStretchRight


def _frame(sh, el, wr, side="left"):
    kps = np.zeros((17, 2), dtype=np.float32)
    if side == "left":
        kps[5], kps[7], kps[9] = sh, el, wr
    else:
        kps[6], kps[8], kps[10] = sh, el, wr
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0, keypoints_2d=kps, scores=scores,
        frame_shape=(720, 1280), keypoints_3d=None,
    )


def test_front_hand_metadata():
    ex = FrontHandStretchLeft()
    assert ex.name == "front_hand_stretch_left"
    assert ex.target.side == "left"
    assert [j.name for j in ex.target.joints] == ["elbow_extension", "arm_elevation"]
    assert CameraView.FRONT in ex.target.valid_views


def test_back_hand_metadata():
    ex = BackHandStretchRight()
    assert ex.name == "back_hand_stretch_right"
    assert ex.target.side == "right"
    assert [j.name for j in ex.target.joints] == ["elbow_extension", "arm_elevation"]


def test_in_target_when_arm_straight_and_horizontal():
    # shoulder->elbow->wrist colinear horizontal: elbow ~180, elevation ~90
    f = _frame((100.0, 100.0), (200.0, 100.0), (300.0, 100.0), side="left")
    for ex in (FrontHandStretchLeft(), BackHandStretchLeft()):
        in_target, _ = score_frame(ex.target, ex.measure(f))
        assert in_target is True, ex.name


def test_out_of_target_when_arm_bent_and_hanging():
    # bent + hanging: elbow ~90, elevation ~0 -> both joints fail
    f = _frame((100.0, 100.0), (100.0, 200.0), (200.0, 200.0), side="left")
    ex = FrontHandStretchLeft()
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert {v.name for v in violations} == {"elbow_extension", "arm_elevation"}


def test_front_and_back_share_metric_but_differ_in_text():
    fh, bh = FrontHandStretchLeft(), BackHandStretchLeft()
    f = _frame((100.0, 100.0), (200.0, 100.0), (300.0, 100.0), side="left")
    assert fh.measure(f) == bh.measure(f)          # identical measurement
    assert fh.display_th != bh.display_th           # different coaching text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/office_syndrome/test_hand_stretches.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'exercises.front_hand_stretch'`

- [ ] **Step 3: Implement the front-hand module**

Create `src/exercises/front_hand_stretch.py`:
```python
from typing import Optional

from analysis.angles import arm_elevation_2d, elbow_extension_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Both hand stretches check the same arm geometry: arm extended straight
# (elbow ~165 deg, tol 20 -> in-target 145..185) and raised to ~shoulder height
# (elevation ~90 deg, tol 25 -> in-target 65..115). COCO-17 has no hand
# keypoints, so the flexor (front) vs extensor (back) difference is conveyed by
# coaching text only -- see the design spec, section 4.
_ELBOW_TARGET_DEG = 165.0
_ELBOW_TOLERANCE_DEG = 20.0
_ELEVATION_TARGET_DEG = 90.0
_ELEVATION_TOLERANCE_DEG = 25.0
_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)
_VALID_VIEWS = (CameraView.FRONT, CameraView.THREE_QUARTER)


def _arm_joints(elbow_hint: str, elevation_hint: str) -> tuple[JointTarget, ...]:
    return (
        JointTarget(
            name="elbow_extension",
            target_deg=_ELBOW_TARGET_DEG,
            tolerance_deg=_ELBOW_TOLERANCE_DEG,
            detail_th=elbow_hint,
        ),
        JointTarget(
            name="arm_elevation",
            target_deg=_ELEVATION_TARGET_DEG,
            tolerance_deg=_ELEVATION_TOLERANCE_DEG,
            detail_th=elevation_hint,
        ),
    )


def _measure_arm(frame: PoseFrame, side: str) -> dict[str, float]:
    return {
        "elbow_extension": elbow_extension_2d(
            frame.keypoints_2d, frame.scores, side=side
        ),
        "arm_elevation": arm_elevation_2d(
            frame.keypoints_2d, frame.scores, side=side
        ),
    }


class FrontHandStretchLeft:
    name = "front_hand_stretch_left"
    display_th = "ยืดข้อมือด้านหน้า (ซ้าย)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนซ้ายให้ตรง", "ยกแขนซ้ายขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "left")


class FrontHandStretchRight:
    name = "front_hand_stretch_right"
    display_th = "ยืดข้อมือด้านหน้า (ขวา)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนขวาให้ตรง", "ยกแขนขวาขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "right")
```

- [ ] **Step 4: Implement the back-hand module**

Create `src/exercises/back_hand_stretch.py` (reuses the front-hand helpers so the shared metric is defined exactly once):
```python
from typing import Optional

from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import PromptTemplate, TargetPose
from exercises.front_hand_stretch import _arm_joints, _measure_arm, _VALID_VIEWS

_HOLD_SECONDS = 25.0
_PROMPT = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)


class BackHandStretchLeft:
    name = "back_hand_stretch_left"
    display_th = "ยืดข้อมือด้านหลัง (ซ้าย)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนซ้ายให้ตรง คว่ำมือลง", "ยกแขนซ้ายขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="left",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "left")


class BackHandStretchRight:
    name = "back_hand_stretch_right"
    display_th = "ยืดข้อมือด้านหลัง (ขวา)"
    target = TargetPose(
        joints=_arm_joints("เหยียดแขนขวาให้ตรง คว่ำมือลง", "ยกแขนขวาขึ้นระดับไหล่"),
        hold_seconds=_HOLD_SECONDS,
        side="right",
        valid_views=_VALID_VIEWS,
    )
    prompt = _PROMPT

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return _measure_arm(frame, "right")
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/office_syndrome/test_hand_stretches.py -v`
Expected: PASS (5 passed)

- [ ] **Step 6: Commit**

```bash
git add src/exercises/front_hand_stretch.py src/exercises/back_hand_stretch.py tests/office_syndrome/test_hand_stretches.py
git commit -m "feat(exercises): front & back hand stretches (left/right)"
```

---

### Task 8: Neck flexion stretch

**Files:**
- Create: `src/exercises/neck_flexion_stretch.py`
- Test: `tests/office_syndrome/test_neck_flexion_stretch.py`

- [ ] **Step 1: Write the failing test**

Create `tests/office_syndrome/test_neck_flexion_stretch.py`:
```python
import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from exercises.neck_flexion_stretch import NeckFlexionStretch


def _frame(ear, shoulder, side="left"):
    kps = np.zeros((17, 2), dtype=np.float32)
    if side == "left":
        kps[3], kps[5] = ear, shoulder   # L_ear, L_shoulder
    else:
        kps[4], kps[6] = ear, shoulder   # R_ear, R_shoulder
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0, keypoints_2d=kps, scores=scores,
        frame_shape=(720, 1280), keypoints_3d=None,
    )


def test_metadata():
    ex = NeckFlexionStretch()
    assert ex.name == "neck_flexion_stretch"
    assert ex.target.side is None
    assert [j.name for j in ex.target.joints] == ["neck_flexion"]
    assert CameraView.SIDE in ex.target.valid_views
    assert CameraView.FRONT not in ex.target.valid_views


def test_in_target_when_head_flexed_forward():
    # ear well forward of and above the shoulder -> ~35 deg forward flexion.
    # neck_flexion_2d = atan2(dx, up_y); dx = ear_x - sh_x = 70, up_y = 100.
    f = _frame(ear=(170.0, 100.0), shoulder=(100.0, 200.0))
    ex = NeckFlexionStretch()
    in_target, _ = score_frame(ex.target, ex.measure(f))
    assert in_target is True


def test_out_of_target_when_head_upright():
    # ear directly above shoulder -> ~0 deg flexion, below the 20 deg floor
    f = _frame(ear=(100.0, 100.0), shoulder=(100.0, 200.0))
    ex = NeckFlexionStretch()
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert violations[0].name == "neck_flexion"
```
(The flexion value for the in-target fixture is `degrees(atan2(70, 100)) ≈ 35°`, inside `35 ± 15`. `neck_flexion_2d` with `side="auto"` uses the left ear+shoulder here since they are the only scored pair.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/office_syndrome/test_neck_flexion_stretch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'exercises.neck_flexion_stretch'`

- [ ] **Step 3: Implement the module**

Create `src/exercises/neck_flexion_stretch.py`:
```python
from typing import Optional

from analysis.angles import neck_flexion_2d
from analysis.camera_view import CameraView
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises._prompts import LIVE_TH, SUMMARY_TH
from exercises.base import JointTarget, PromptTemplate, TargetPose

# Chin-to-chest flexion. neck_flexion_2d reads the ear-forward-of-shoulder angle,
# which is only visible from three-quarter / side framing -- pure front collapses
# the signal (same constraint as the CVA metric). Target 35 deg forward flexion
# with 15 deg tolerance => in-target when flexion >= ~20 deg.
_FLEXION_TARGET_DEG = 35.0
_FLEXION_TOLERANCE_DEG = 15.0
_HOLD_SECONDS = 25.0


class NeckFlexionStretch:
    name = "neck_flexion_stretch"
    display_th = "ก้มคอไปด้านหน้า"
    target = TargetPose(
        joints=(
            JointTarget(
                name="neck_flexion",
                target_deg=_FLEXION_TARGET_DEG,
                tolerance_deg=_FLEXION_TOLERANCE_DEG,
                detail_th="ก้มคางลงหาอกอีกนิด",
            ),
        ),
        hold_seconds=_HOLD_SECONDS,
        side=None,
        valid_views=(CameraView.THREE_QUARTER, CameraView.SIDE),
    )
    prompt = PromptTemplate(live=LIVE_TH, summary=SUMMARY_TH)

    def measure(
        self, frame: PoseFrame, baseline: Optional[BaselinePose] = None
    ) -> dict[str, float]:
        return {
            "neck_flexion": neck_flexion_2d(
                frame.keypoints_2d, frame.scores, side="auto"
            )
        }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/office_syndrome/test_neck_flexion_stretch.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/exercises/neck_flexion_stretch.py tests/office_syndrome/test_neck_flexion_stretch.py
git commit -m "feat(exercises): neck flexion stretch"
```

---

## Phase 3 — Registry

### Task 9: Register the 8 new exercises

**Files:**
- Modify: `src/exercises/__init__.py`
- Test: `tests/office_syndrome/test_exercises_registry.py` (modify)

- [ ] **Step 1: Update the registry test**

Replace the body of `tests/office_syndrome/test_exercises_registry.py` with:
```python
from exercises import EXERCISES

EXPECTED_KEYS = {
    "neck_stretch_left",
    "neck_stretch_right",
    "shoulder_stretch_left",
    "shoulder_stretch_right",
    "chest_shoulder_stretch",
    "front_hand_stretch_left",
    "front_hand_stretch_right",
    "back_hand_stretch_left",
    "back_hand_stretch_right",
    "neck_flexion_stretch",
}


def test_registry_contains_all_office_syndrome_exercises():
    assert EXPECTED_KEYS.issubset(set(EXERCISES.keys()))


def test_every_exercise_has_required_attrs():
    for key, ex in EXERCISES.items():
        assert ex.name == key, f"key/name mismatch for {key}"
        assert ex.display_th, f"{key} missing display_th"
        assert ex.target.joints, f"{key} has no target joints"
        assert ex.prompt.live, f"{key} missing live prompt"
        assert ex.prompt.summary, f"{key} missing summary prompt"


def test_measure_returns_every_declared_joint_name():
    """Each exercise's measure() must return a value for every declared joint
    (NaN is allowed) so score_frame never sees an undeclared/missing key."""
    import numpy as np
    from analysis.types import PoseFrame

    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.ones(17, dtype=np.float32)
    frame = PoseFrame(
        timestamp=0.0, keypoints_2d=kps, scores=scores,
        frame_shape=(720, 1280), keypoints_3d=None,
    )
    for key, ex in EXERCISES.items():
        measured = ex.measure(frame)
        declared = {j.name for j in ex.target.joints}
        assert declared.issubset(set(measured.keys())), f"{key} missing a joint"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/office_syndrome/test_exercises_registry.py -v`
Expected: FAIL (the new keys are not yet registered)

- [ ] **Step 3: Update the registry**

Replace `src/exercises/__init__.py` with:
```python
"""Exercise registry. Each submodule registers its exercises here."""

from exercises.back_hand_stretch import BackHandStretchLeft, BackHandStretchRight
from exercises.base import Exercise
from exercises.chest_shoulder_stretch import ChestShoulderStretch
from exercises.front_hand_stretch import FrontHandStretchLeft, FrontHandStretchRight
from exercises.neck_flexion_stretch import NeckFlexionStretch
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight
from exercises.shoulder_stretch import ShoulderStretchLeft, ShoulderStretchRight


EXERCISES: dict[str, Exercise] = {
    "neck_stretch_left": NeckStretchLeft(),
    "neck_stretch_right": NeckStretchRight(),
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

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/office_syndrome/test_exercises_registry.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Run the full suite + lint**

Run: `uv run pytest && uv run ruff check`
Expected: all tests pass (the original 169 + the new ones), no lint errors.

- [ ] **Step 6: Commit**

```bash
git add src/exercises/__init__.py tests/office_syndrome/test_exercises_registry.py
git commit -m "feat(exercises): register 5 remaining office-syndrome stretches"
```

---

## Done criteria

- `from exercises import EXERCISES` exposes all 10 keys; every value satisfies the `Exercise` protocol.
- `analysis/angles.py` gained exactly `cross_body_adduction_2d`, `elbow_extension_2d`, `arm_elevation_2d`; no existing function changed.
- `neck_stretch.py`, `rules_hold.py`, `phases.py`, `calibration.py`, `app.py`, `pose2d.py` are unchanged (git diff touches only `angles.py`, the new exercise files, `exercises/__init__.py`, and tests).
- Full suite green; all new tests are pure-logic (no model weights).
```
