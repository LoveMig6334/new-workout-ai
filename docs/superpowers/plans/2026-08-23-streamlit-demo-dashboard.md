# Streamlit Demo Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the OpenCV debug loop with a presentation-ready Streamlit dashboard that visualizes all six stages of the neck-stretch AI pipeline live, backed by a headless engine that is reusable by a future streaming server.

**Architecture:** The pipeline is extracted out of `src/app.py` into `src/engine/` — a daemon-threaded `PipelineEngine` that owns camera, models, FSM, scoring, LLM and TTS, and publishes three read-only surfaces: an immutable `EngineSnapshot`, an append-only `EventLog`, and a `MetricSeries` ring buffer. `src/webui/` is a pure consumer: independent `st.fragment(run_every=…)` blocks poll those surfaces at per-component rates. A `FakeEngine` implements the same protocol so the entire UI is testable and rehearsable with zero models loaded.

**Tech Stack:** Python 3.12 + `uv`; Streamlit ≥ 1.49 (fragments, `width="stretch"`, `streamlit.testing.v1.AppTest`); Plotly for the gauge and the 3-D rig; OpenCV for frame encoding only; existing rtmlib/ONNX-CoreML `Pose2D`, MotionBERT `Pose3D`, mlx-vlm `ThaiCoachLLM`, mlx-audio `VoxCPMTTS`; `ffmpeg` (PATH, else `imageio-ffmpeg`) for MP3 encoding.

**Spec:** `docs/superpowers/specs/2026-08-23-streamlit-demo-dashboard-design.md`

## Global Constraints

- Python 3.12 via `uv` only — every command is `uv run …`. Never invoke bare `python`/`pytest`.
- `pytest.ini_options.pythonpath` becomes `["src"]` (the `"research"` entry is removed in Task 1). Tests import as `from engine.events import …`, `from analysis.angles import …`.
- **`src/engine/` must not import `streamlit`, and must never call `cv2.imshow` / `cv2.waitKey` / `cv2.namedWindow`.** It is the object a future FastAPI/WebRTC server wraps.
- **`src/webui/` must not import `pose2d`, `pose3d`, `feedback.llm`, or `mlx*`.** It talks only to the `EngineHandle` protocol.
- Streamlit version floor `streamlit>=1.49,<2`; Plotly floor `plotly>=5.24`.
- All user-visible coaching copy stays **Thai**, short and polite, matching the existing tone in `src/feedback/prompt_th.py` and `src/exercises/_prompts.py`. UI chrome labels (panel titles, buttons) are English.
- Audio plays on the **laptop speakers** through the existing `TTSWorker`/`afplay` path. The browser only replays archived clips. Do not add browser autoplay.
- Frames cross the engine→UI boundary **only as JPEG bytes**, encoded on the engine thread. The UI never receives a raw `np.ndarray` frame.
- Every task ends with `uv run pytest` green and `uv run ruff check && uv run ruff format` clean before the commit step.
- Commit messages follow the repo convention (`feat:` / `refactor:` / `chore:` prefixes, imperative mood).
- The exercise scope is **neck stretch only**. The other five appear in the UI exercise picker greyed out / labelled "coming soon" (`st.selectbox` cannot disable options; a caption under the picker lists them).

## File Structure

**Created**

| Path | Responsibility |
|---|---|
| `src/engine/__init__.py` | `EngineHandle` protocol + public re-exports |
| `src/engine/events.py` | `EventKind`, `PipelineEvent`, thread-safe `EventLog` (+ JSONL sink) |
| `src/engine/timeline.py` | Pure `plan_timeline()` / `merge_timeline()` for the routine strip |
| `src/engine/state.py` | Frozen per-stage snapshots, `EngineSnapshot`, `MetricSeries` ring buffer |
| `src/engine/session.py` | `SessionPaths` — `runs/<id>/` layout, manifest, session discovery |
| `src/engine/audio_archive.py` | `AudioClip`, `AudioArchive` — WAV/AIFF → MP3, `index.json` |
| `src/engine/overlay.py` | COCO-17 skeleton + tilt-reference overlay (ported from `screens.py`) |
| `src/engine/encode.py` | Frame downscale + JPEG encode |
| `src/engine/engine.py` | `EngineConfig`, `PipelineEngine` — the daemon-threaded pipeline |
| `src/engine/fake.py` | `FakeEngine` — scripted `EngineHandle` with no models, for tests + rehearsal |
| `src/webui/app.py` | Streamlit entry point: page config, shell, page dispatch |
| `src/webui/nav.py` | Nav rail items, collapse CSS (pure helpers) |
| `src/webui/runtime.py` | Cached engine handle, session state, control bar |
| `src/webui/format.py` | Pure display formatters (durations, pills, severity bars) |
| `src/webui/components/stage_card.py` | Shared panel chrome |
| `src/webui/components/video.py` | Camera + pose panels |
| `src/webui/components/rig3d.py` | Plotly 3-D rig |
| `src/webui/components/scoring.py` | Gauge, violations, score breakdown |
| `src/webui/components/llm_panel.py` | Prompt/response feed |
| `src/webui/components/audio_panel.py` | Clip archive with players |
| `src/webui/components/timeline.py` | Planned-vs-actual routine strip |
| `src/webui/pages/home.py` | Home page composition |
| `src/webui/pages/log.py` | Log page composition |
| `tests/engine/…` | Tests for every engine module |
| `tests/webui/…` | Pure-formatter tests + `AppTest` smoke tests |

**Modified**

| Path | Change |
|---|---|
| `pyproject.toml` | Drop `"research"` from `pythonpath`; add `streamlit`, `plotly`, `imageio-ffmpeg`; drop `pycocotools`, `coremltools`; add `src/engine`, `src/webui` to the hatch wheel packages |
| `scripts/make_present_figs.py:371` | Drop the `research/**/*.json` glob from `fig07_frontier` |
| `src/pose2d.py:194-266` | Delete `StudentPose2D` |
| `src/analysis/types.py` | Delete `PhaseState`, `RepAnalysis` |
| `src/analysis/phases.py` | Delete `SquatFSM` + the `knee_angles` import + `STAND_THRESHOLD`/`BOTTOM_THRESHOLD`, keep `HoldFSM` |
| `src/feedback/llm.py` | Drop the `RepAnalysis` branch; `warmup()` uses a `HoldAnalysis` dummy |
| `src/feedback/prompt_th.py` | Drop `SYSTEM_TH` + `build_user_prompt` |
| `src/feedback/worker.py` | Reword the docstring that lists `RepAnalysis` as a payload type |
| `tests/pipeline/test_worker.py` | `FakeLLM` + helper build a `HoldAnalysis` instead of `RepAnalysis` |
| `tests/README.md` | Drop the `tests/squat/` section; recompute per-section counts (Task 16) |
| `src/feedback/tts.py` | `TTSWorker(tts, on_clip=None)` hook for the audio archive |
| `main.py` | Launches `streamlit run src/webui/app.py` |
| `README.md`, `CLAUDE.md` | Rewritten run/architecture sections |

**Deleted**

`research/`, `tests/compression/`, `notebooks/compression_pipeline/`,
`src/analysis/rules_squat.py`, `tests/squat/`,
`src/app.py`, `src/screens.py`, `src/selector.py`, `src/render.py`,
`src/test_2D_3D.py`, `tests/pipeline/test_render.py`,
`tests/office_syndrome/test_app_loop.py`, `tests/office_syndrome/test_screens.py`.

---

## Phase 0 — Narrow the codebase

### Task 1: Close the model-compression research track

**Files:**
- Delete: `research/` (whole tree), `tests/compression/` (whole tree), `notebooks/compression_pipeline/` (whole tree)
- Modify: `pyproject.toml`
- Modify: `src/pose2d.py:194-266` (delete `StudentPose2D`)
- Modify: `scripts/make_present_figs.py:371` (drop the `research/**/*.json` glob)

**Interfaces:**
- Consumes: nothing.
- Produces: `pyproject.toml` with `pythonpath = ["src"]` and the new dependencies (`streamlit>=1.49,<2`, `plotly>=5.24`, `imageio-ffmpeg>=0.5`, `pandas>=2.2`) that every later task relies on.

- [ ] **Step 1: Confirm nothing outside the deleted trees imports them**

Run:
```bash
grep -rn "StudentPose2D\|from compression\|import compression\|research/" --include='*.py' src tests scripts main.py
```
Expected: only `src/pose2d.py` (the `StudentPose2D` class definition at line 194
plus its local `from compression…` imports at 207/213/224), files under
`tests/compression/`, and one extra hit — `scripts/make_present_figs.py:371`,
which globs `ROOT.glob("research/**/*.json")` inside `fig07_frontier()`. After
Task 1 that glob just matches nothing (the function already falls back to
`"No frontier data"` when `data is None`), so it is harmless, but clean it up
anyway in Step 1b. If anything else appears, stop and report it — the deletion
list in the spec is then incomplete.

Also note: `notebooks/compression_pipeline/*.ipynb` (five notebooks,
`01_teacher_softlabels` … `05_frontier`) import `compression.*` and become stale
once `research/` is gone. They are research-track artifacts and go with it
(Step 2). `grep` with `--include='*.py'` does not see them — do not be surprised
that they are absent from the output above.

- [ ] **Step 1b: Drop the `research/` glob in `scripts/make_present_figs.py`**

Minimal edit — keep the function and its `**/frontier*.json` fallback, just
remove the dead glob at line 371:

```python
    candidates = list(ROOT.glob("**/frontier*.json"))
```

(replacing the two-line `list(ROOT.glob("research/**/*.json")) + list(
ROOT.glob("**/frontier*.json"))` expression).

- [ ] **Step 2: Delete the research tree and its tests**

```bash
git rm -r --quiet research tests/compression notebooks/compression_pipeline
rm -rf research tests/compression notebooks/compression_pipeline
```

(`git rm` leaves untracked `__pycache__/` dirs behind at every nesting level;
the `rm -rf` of the whole trees is what actually empties them. Verify with
`ls research tests/compression notebooks/compression_pipeline` — expected:
three "No such file or directory" errors.)

- [ ] **Step 3: Delete `StudentPose2D`**

Open `src/pose2d.py` and delete everything from `class StudentPose2D:` (line 194)
to the end of the file. Verify the file now ends with the `Pose2D.infer_with_heatmaps`
method and that `import coremltools`-style imports local to `StudentPose2D` went
with it:

```bash
tail -5 src/pose2d.py
grep -n "coremltools\|mlpackage" src/pose2d.py
```
Expected: no output from the second command.

- [ ] **Step 4: Update `pyproject.toml`**

Change the pytest pythonpath:
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Add the dashboard dependencies to `[project].dependencies`:
```toml
    "streamlit>=1.49,<2",
    "plotly>=5.24",
    "imageio-ffmpeg>=0.5",
    "pandas>=2.2",
```
(`pandas` is a transitive dependency of Streamlit, but `webui/pages/log.py` and
`scripts/plot_scoring_heatmap.py` import it directly, so declare it.)

Remove the two compression-only dependencies from `[project].dependencies`
(currently lines 24-25):
```toml
    "pycocotools>=2.0.11",
    "coremltools>=9.0",
```
Confirm first that nothing left in the tree imports them:
```bash
grep -rn "pycocotools\|coremltools" --include='*.py' src scripts main.py
```
Expected: no output (before Step 3 the only hits were `src/pose2d.py:199,203`
inside `StudentPose2D`; `pycocotools` was used only by `research/`).

Extend the hatch wheel packages (the key exists at `pyproject.toml:52-53`) so
the new packages created in later tasks ship with the wheel:
```toml
[tool.hatch.build.targets.wheel]
packages = ["src/analysis", "src/feedback", "src/engine", "src/webui"]
```
(Hatch tolerates the two directories not existing yet; they are created in
Phase 1.)

- [ ] **Step 5: Sync and run the suite**

Run:
```bash
uv sync --all-extras && uv run pytest -q -k "not smoke"
```
Expected: PASS, with the compression tests gone from the collected count.

- [ ] **Step 6: Verify Streamlit and Plotly import**

Run:
```bash
uv run python -c "import streamlit, plotly; print(streamlit.__version__, plotly.__version__)"
```
Expected: a version ≥ 1.49 and ≥ 5.24.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "chore: close the model-compression research track, add dashboard deps"
```

---

### Task 2: Delete the parked squat mode

**Files:**
- Delete: `src/analysis/rules_squat.py`, `tests/squat/` (whole tree), `notebooks/squat_test_pipeline/` (whole tree)
- Modify: `src/analysis/types.py` (drop `PhaseState`, `RepAnalysis`)
- Modify: `src/analysis/phases.py` (drop `SquatFSM`)
- Modify: `src/feedback/llm.py`, `src/feedback/prompt_th.py`, `src/feedback/worker.py` (docstring)
- Modify: `tests/pipeline/test_types.py`, `tests/pipeline/test_llm_smoke.py`, `tests/pipeline/test_worker.py`

**Interfaces:**
- Consumes: Task 1's clean tree.
- Produces: `ThaiCoachLLM.generate(payload, exercise=…)` now accepts only
  `HoldAnalysis` and `LiveSnapshot`; `ThaiCoachLLM.warmup()` takes no arguments and
  self-builds a `HoldAnalysis` dummy. `analysis.phases` exports only `HoldFSM`.

- [ ] **Step 1: Update `tests/pipeline/test_types.py` to drop squat coverage**

Delete the `PhaseState` / `RepAnalysis` import lines and these four tests:
`test_phase_state_enum`, `test_rep_analysis_defaults`,
`test_rep_analysis_has_default_metric_source_3d`,
`test_rep_analysis_accepts_2d_metric_source`. The import block becomes:

```python
import numpy as np
from analysis.types import (
    PoseFrame,
    HoldState,
    HoldAnalysis,
    LiveSnapshot,
    RuleViolation,
)
```

- [ ] **Step 2: Run the test file to confirm it still passes**

Run: `uv run pytest tests/pipeline/test_types.py -q`
Expected: PASS — the remaining tests don't touch squat types, so the file is
green both before and after the source deletion in Step 3. This step is the
guard that we edited the test file, not the source, first.

- [ ] **Step 2b: Rewrite `tests/pipeline/test_worker.py` off `RepAnalysis`**

The worker tests currently drive `LLMWorker` with `RepAnalysis` payloads and a
`FakeLLM` that reads `rep.rep_index`. Replace the imports, the fake, and the
helper with a `HoldAnalysis`-based equivalent (the test bodies stay as they
are, except `make_rep(i)` → `make_hold(i)`):

```python
import time
from feedback.worker import LLMWorker
from analysis.types import HoldAnalysis


class FakeLLM:
    def __init__(self, delay: float = 0.05):
        self.delay = delay
        self.calls = 0

    def generate(self, payload, max_tokens: int = 120, frame_bgr=None, **kwargs) -> str:
        time.sleep(self.delay)
        self.calls += 1
        return f"feedback for rep {payload.drift_count}"


def make_hold(idx: int) -> HoldAnalysis:
    return HoldAnalysis(
        exercise_name="neck_stretch_left",
        score=80,
        components={"duration": 40, "precision": 25, "stability": 15},
        violations=[],
        in_target_ms=20_000,
        drift_count=idx,
    )
```

`drift_count` carries the submission index so the existing assertions
(`"feedback for rep 0"`, `"feedback for rep 4"`) keep working unchanged. Then
replace every `make_rep(` with `make_hold(` in the two test functions.

Run: `uv run pytest tests/pipeline/test_worker.py -q`
Expected: PASS (2 tests).

- [ ] **Step 2c: Reword the `LLMWorker` docstring**

`src/feedback/worker.py:8` reads
`Accepts any payload type (RepAnalysis, HoldAnalysis, LiveSnapshot, etc.) via submit().`
Change it to:
```python
    Accepts any payload type (HoldAnalysis, LiveSnapshot, etc.) via submit().
```

- [ ] **Step 3: Delete the squat source**

```bash
git rm --quiet -r src/analysis/rules_squat.py tests/squat
rm -rf notebooks/squat_test_pipeline
```

In `src/analysis/types.py` delete the `PhaseState` enum (lines 7-11) and the
`RepAnalysis` dataclass (lines 33-45). The file keeps `PoseFrame`,
`RuleViolation`, `HoldState`, `HoldAnalysis`, `LiveSnapshot`.

In `src/analysis/phases.py` delete `class SquatFSM`, delete
`from analysis.angles import knee_angles` (line 5) and the two squat-only
constants `STAND_THRESHOLD = 160.0` / `BOTTOM_THRESHOLD = 100.0` (lines 9-10 —
`knee_angles` is otherwise unused and ruff F401 fires), and change the
`analysis.types` import (line 6) to:
```python
from analysis.types import HoldState
```
The file's header should then be just `dataclass` / `typing` / `numpy` imports
followed by the `HoldState` import and `class HoldFSM`.

`notebooks/squat_test_pipeline/` goes with the mode it demonstrates — its two
notebooks import `SquatFSM`, `analysis.rules_squat.score_rep` and `PhaseState`,
so they would fail on the next kernel run. Confirm no other notebook depends on
squat symbols:

```bash
grep -rl "SquatFSM\|rules_squat\|score_rep\|PhaseState" notebooks/ 2>/dev/null
```
Expected: no output.

- [ ] **Step 4: Rewrite the LLM squat branch**

In `src/feedback/llm.py`, change the import to drop `RepAnalysis`:
```python
from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
```
Drop `SYSTEM_TH` and `build_user_prompt` from the `feedback.prompt_th` import,
delete the `isinstance(payload, RepAnalysis)` branch, and replace `warmup()`:

```python
    def warmup(self):
        """First call is slow due to compilation. Run once at app start."""
        from exercises.neck_stretch import NeckStretchLeft

        dummy = HoldAnalysis(
            exercise_name="warmup",
            score=50,
            components={"duration": 25, "precision": 15, "stability": 10},
            violations=[RuleViolation("head_lateral_tilt", 0.5, "เอียงคอเพิ่ม")],
            in_target_ms=0,
            drift_count=0,
        )
        _ = self.generate(dummy, max_tokens=16, exercise=NeckStretchLeft())
```

In `src/feedback/prompt_th.py` delete `SYSTEM_TH` and `build_user_prompt`, and
change the first import line to:
```python
from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
```

- [ ] **Step 5: Fix the LLM smoke test**

In `tests/pipeline/test_llm_smoke.py` delete the squat test (the one importing
`RepAnalysis`), keeping the `HoldAnalysis` test. Confirm no `RepAnalysis`
reference survives anywhere:

```bash
grep -rn "RepAnalysis\|SquatFSM\|PhaseState\|rules_squat\|build_user_prompt\|SYSTEM_TH\b" --include='*.py' src tests scripts main.py
```
Expected: no output.

- [ ] **Step 6: Run the suite**

Run: `uv run pytest -q -k "not smoke" && uv run ruff check`
Expected: PASS, clean.

Note: `src/app.py` still imports fine — it never referenced squat symbols. It
stays runnable until Task 15.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor: remove the parked squat mode"
```

---

## Phase 1 — Headless engine core (pure, no models)

### Task 3: Structured event log

**Files:**
- Create: `src/engine/__init__.py`, `src/engine/events.py`
- Test: `tests/engine/__init__.py`, `tests/engine/test_events.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `EventKind` (str enum) and stage constants `STAGE_CAMERA/POSE/SCORING/LLM/VOICE/ROUTINE/SYSTEM`.
  - `PipelineEvent(seq: int, ts: float, elapsed_s: float, kind: str, stage: str, message: str, data: dict)` — frozen, `.to_dict()`, `.to_json()`.
  - `EventLog(maxlen: int = 5000, path: Path | None = None, origin: float | None = None)` with
    `append(kind, stage, message, data=None, ts=None) -> PipelineEvent`,
    `since(seq: int) -> list[PipelineEvent]`, `all() -> list[PipelineEvent]`,
    `last_seq() -> int`, `set_origin(ts: float) -> None`.
    Every later task appends through this object; the UI reads via `since()`.

- [ ] **Step 1: Write the failing test**

Create `tests/engine/__init__.py` (empty) and `tests/engine/test_events.py`:

```python
import json
import threading

from engine.events import STAGE_LLM, STAGE_ROUTINE, EventKind, EventLog


def test_append_assigns_increasing_seq_starting_at_one():
    log = EventLog(origin=100.0)
    a = log.append(EventKind.SET_STARTED, STAGE_ROUTINE, "set 1", ts=100.5)
    b = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=101.0)
    assert (a.seq, b.seq) == (1, 2)
    assert log.last_seq() == 2


def test_elapsed_is_relative_to_origin():
    log = EventLog(origin=100.0)
    ev = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=103.25)
    assert ev.elapsed_s == 3.25


def test_since_returns_only_newer_events():
    log = EventLog(origin=0.0)
    log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=1.0)
    second = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "2", ts=2.0)
    assert [e.seq for e in log.since(1)] == [second.seq]
    assert log.since(99) == []


def test_data_payload_round_trips_through_json():
    log = EventLog(origin=0.0)
    ev = log.append(
        EventKind.LLM_RESULT, STAGE_LLM, "ok", data={"latency_ms": 1234.5}, ts=1.0
    )
    parsed = json.loads(ev.to_json())
    assert parsed["kind"] == "llm_result"
    assert parsed["data"]["latency_ms"] == 1234.5


def test_maxlen_drops_oldest_but_keeps_seq_monotonic():
    log = EventLog(maxlen=3, origin=0.0)
    for i in range(5):
        log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, str(i), ts=float(i))
    assert [e.seq for e in log.all()] == [3, 4, 5]


def test_appends_are_thread_safe():
    log = EventLog(origin=0.0)

    def worker():
        for _ in range(100):
            log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "x", ts=0.0)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seqs = [e.seq for e in log.all()]
    assert len(set(seqs)) == 400


def test_writes_jsonl_sink_when_path_given(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(path=path, origin=0.0)
    log.append(EventKind.SESSION_START, STAGE_ROUTINE, "go", ts=0.0)
    log.append(EventKind.ROUTINE_COMPLETE, STAGE_ROUTINE, "done", ts=9.0)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["kind"] == "routine_complete"
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `uv run pytest tests/engine/test_events.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine'`.

- [ ] **Step 3: Write the implementation**

Create `src/engine/__init__.py`:

```python
"""Headless pipeline engine. No Streamlit, no OpenCV GUI — this is the object a
future streaming server wraps (see CLAUDE.md "streaming server for mobile
client"). The Streamlit UI in `src/webui/` is a pure consumer of EngineHandle."""

from engine.events import EventKind, EventLog, PipelineEvent

__all__ = ["EventKind", "EventLog", "PipelineEvent"]
```

Create `src/engine/events.py`:

```python
"""Append-only, sequence-numbered event stream for the pipeline.

Every meaningful thing that happens during a session becomes a PipelineEvent:
phase changes, countdown ticks, LLM submissions, spoken clips, drifts. The UI
polls with `since(seq)` and renders them on the timeline and the Log page; the
JSONL sink makes a run reviewable after the demo.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

# Which UI stage card an event belongs to. The Home page highlights the card
# whose stage just fired, so the audience can follow the data flow.
STAGE_CAMERA = "camera"
STAGE_POSE = "pose"
STAGE_SCORING = "scoring"
STAGE_LLM = "llm"
STAGE_VOICE = "voice"
STAGE_ROUTINE = "routine"
STAGE_SYSTEM = "system"


class EventKind(str, Enum):
    SESSION_START = "session_start"
    MODEL_LOADED = "model_loaded"
    CAMERA_CONNECTED = "camera_connected"
    CAMERA_LOST = "camera_lost"
    PHASE_CHANGE = "phase_change"
    POSITION_OK = "position_ok"
    CALIBRATED = "calibrated"
    CALIBRATION_FAILED = "calibration_failed"
    COUNTDOWN = "countdown"
    SET_STARTED = "set_started"
    SET_COMPLETE = "set_complete"
    SWITCH_SIDES = "switch_sides"
    ROUTINE_COMPLETE = "routine_complete"
    DRIFT = "drift"
    VIEW_INVALID = "view_invalid"
    VIEW_OK = "view_ok"
    LLM_SUBMIT = "llm_submit"
    LLM_RESULT = "llm_result"
    TTS_CUE = "tts_cue"
    TTS_SPEAK = "tts_speak"
    AUDIO_SAVED = "audio_saved"
    ERROR = "error"


@dataclass(frozen=True)
class PipelineEvent:
    seq: int
    ts: float
    elapsed_s: float
    kind: str
    stage: str
    message: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "elapsed_s": round(self.elapsed_s, 3),
            "kind": self.kind,
            "stage": self.stage,
            "message": self.message,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class EventLog:
    """Thread-safe bounded event stream with an optional JSONL sink.

    `maxlen` bounds only what is kept in memory for the UI; the JSONL sink (when
    a `path` is given) receives every event, so nothing is lost from the record.
    """

    def __init__(
        self,
        maxlen: int = 5000,
        path: Optional[Path] = None,
        origin: Optional[float] = None,
    ):
        self._lock = threading.Lock()
        # Separate lock for the JSONL sink: three threads append (pipeline,
        # LLMWorker, TTSWorker on_clip) and `open("a")` + write is not atomic
        # across them. Keeping disk I/O off `_lock` keeps `since()` snappy.
        self._io_lock = threading.Lock()
        self._events: deque[PipelineEvent] = deque(maxlen=maxlen)
        self._seq = 0
        self._origin = origin
        self._path = Path(path) if path else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.touch()

    def set_origin(self, ts: float) -> None:
        """Set t=0 for `elapsed_s`. Called when the routine actually starts."""
        with self._lock:
            self._origin = ts

    def append(
        self,
        kind: EventKind | str,
        stage: str,
        message: str = "",
        data: Optional[dict] = None,
        ts: Optional[float] = None,
    ) -> PipelineEvent:
        with self._lock:
            self._seq += 1
            stamp = time.monotonic() if ts is None else ts
            if self._origin is None:
                self._origin = stamp
            ev = PipelineEvent(
                seq=self._seq,
                ts=stamp,
                elapsed_s=stamp - self._origin,
                kind=kind.value if isinstance(kind, EventKind) else str(kind),
                stage=stage,
                message=message,
                data=dict(data or {}),
            )
            self._events.append(ev)
            path = self._path
        if path is not None:
            # Outside `_lock` so a slow disk never stalls `since()`/`append()`
            # callers, but under `_io_lock` because several threads append
            # concurrently. Lines may land slightly out of seq order across
            # threads; readers sort by `seq`.
            with self._io_lock:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(ev.to_json() + "\n")
        return ev

    def since(self, seq: int) -> list[PipelineEvent]:
        with self._lock:
            return [e for e in self._events if e.seq > seq]

    def all(self) -> list[PipelineEvent]:
        with self._lock:
            return list(self._events)

    def last_seq(self) -> int:
        with self._lock:
            return self._seq
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/engine/test_events.py -q`
Expected: PASS (7 tests).

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/engine tests/engine
git commit -m "feat(engine): structured pipeline event log"
```

---

### Task 4: Routine timeline (planned vs actual)

**Files:**
- Create: `src/engine/timeline.py`
- Test: `tests/engine/test_timeline.py`

**Interfaces:**
- Consumes: `routine.RoutineConfig`, `engine.events.PipelineEvent`.
- Produces:
  - `TimelineEntry(key, kind, label_th, label_en, stage, offset_s, duration_s, set_index, side)` — frozen.
  - `plan_timeline(config: RoutineConfig) -> tuple[TimelineEntry, ...]`, with `t=0` at the **countdown of set 0** (positioning is variable-length and is rendered by the UI as a separate pre-step).
  - `timeline_duration_s(entries) -> float`.
  - `TimelineMarker(offset_s, kind, stage, label)` and `TimelineRow(entry, status, progress, markers)`.
  - `merge_timeline(entries, events, t0, now) -> tuple[TimelineRow, ...]` — `status` is `"pending" | "active" | "done"`.
  - `MARKER_KINDS: frozenset[str]` — which event kinds get pinned onto the strip.
- Note: the planned strip starts at the first countdown (`t0` = routine start after positioning); POSITIONING has no fixed duration, so it is rendered by the UI as a pre-`t0` "positioning" pill rather than a planned segment. Spec §5.2.6 is amended accordingly.

- [ ] **Step 1: Write the failing test**

Create `tests/engine/test_timeline.py`:

```python
from engine.events import STAGE_VOICE, EventKind, PipelineEvent
from engine.timeline import (
    merge_timeline,
    plan_timeline,
    timeline_duration_s,
)
from routine import RoutineConfig


def test_plan_has_countdown_and_hold_per_set_plus_transitions_and_summary():
    entries = plan_timeline(RoutineConfig())
    kinds = [e.kind for e in entries]
    assert kinds == [
        "countdown", "hold", "transition",
        "countdown", "hold", "transition",
        "countdown", "hold", "transition",
        "countdown", "hold",
        "summary",
    ]


def test_offsets_accumulate_from_zero():
    entries = plan_timeline(RoutineConfig())
    by_key = {e.key: e for e in entries}
    assert by_key["set0_countdown"].offset_s == 0.0
    assert by_key["set0_hold"].offset_s == 3.0
    assert by_key["set0_transition"].offset_s == 28.0
    assert by_key["set1_countdown"].offset_s == 31.0
    assert by_key["summary"].offset_s == 121.0


def test_total_duration_matches_config():
    entries = plan_timeline(RoutineConfig())
    assert timeline_duration_s(entries) == 131.0


def test_sides_alternate_and_are_carried_on_hold_entries():
    holds = [e for e in plan_timeline(RoutineConfig()) if e.kind == "hold"]
    assert [h.side for h in holds] == ["left", "right", "left", "right"]


def test_shorter_config_shrinks_the_plan():
    cfg = RoutineConfig(hold_s=5.0, order=("left", "right"), countdown_s=1)
    entries = plan_timeline(cfg)
    assert [e.kind for e in entries] == [
        "countdown", "hold", "transition", "countdown", "hold", "summary"
    ]
    assert timeline_duration_s(entries) == 1 + 5 + 3 + 1 + 5 + cfg.summary_s


def test_merge_marks_done_active_and_pending():
    entries = plan_timeline(RoutineConfig())
    rows = merge_timeline(entries, [], t0=1000.0, now=1010.0)
    by_key = {r.entry.key: r for r in rows}
    assert by_key["set0_countdown"].status == "done"
    assert by_key["set0_hold"].status == "active"
    assert by_key["set1_hold"].status == "pending"


def test_active_row_reports_progress():
    entries = plan_timeline(RoutineConfig())
    rows = merge_timeline(entries, [], t0=0.0, now=3.0 + 12.5)
    hold = next(r for r in rows if r.entry.key == "set0_hold")
    assert hold.status == "active"
    assert abs(hold.progress - 0.5) < 1e-6


def test_markers_attach_to_the_segment_containing_them():
    entries = plan_timeline(RoutineConfig())
    ev = PipelineEvent(
        seq=1,
        ts=1010.0,
        elapsed_s=10.0,
        kind=EventKind.TTS_SPEAK.value,
        stage=STAGE_VOICE,
        message="เอียงคอเพิ่มอีกนิด",
        data={},
    )
    rows = merge_timeline(entries, [ev], t0=1000.0, now=1010.0)
    hold = next(r for r in rows if r.entry.key == "set0_hold")
    assert len(hold.markers) == 1
    assert hold.markers[0].offset_s == 10.0
    assert hold.markers[0].label == "เอียงคอเพิ่มอีกนิด"


def test_non_marker_events_are_ignored():
    entries = plan_timeline(RoutineConfig())
    ev = PipelineEvent(
        seq=1, ts=1010.0, elapsed_s=10.0, kind=EventKind.PHASE_CHANGE.value,
        stage="routine", message="hold", data={},
    )
    rows = merge_timeline(entries, [ev], t0=1000.0, now=1010.0)
    assert all(not r.markers for r in rows)
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `uv run pytest tests/engine/test_timeline.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.timeline'`.

- [ ] **Step 3: Write the implementation**

Create `src/engine/timeline.py`:

```python
"""The routine timeline — what *will* happen during one exercise, and what
actually did.

`plan_timeline` is derived purely from RoutineConfig, so the UI can draw the
whole 2-minute strip the moment the user presses Start. `merge_timeline` folds
the live event stream onto it: each planned segment gets a status and any
dynamic events (spoken cues, coaching, drift, bad framing) that landed inside it.

t = 0 is the countdown of set 0. Positioning has no fixed length (it ends when
the user holds still), so the UI renders it as a separate pre-step chip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from engine.events import EventKind
from routine import RoutineConfig

_SIDE_TH = {"left": "ซ้าย", "right": "ขวา"}

# Event kinds that get pinned onto the strip as markers.
MARKER_KINDS = frozenset(
    {
        EventKind.TTS_CUE.value,
        EventKind.TTS_SPEAK.value,
        EventKind.LLM_RESULT.value,
        EventKind.DRIFT.value,
        EventKind.VIEW_INVALID.value,
        EventKind.SET_COMPLETE.value,
    }
)


@dataclass(frozen=True)
class TimelineEntry:
    key: str
    kind: str  # countdown | hold | transition | summary
    label_th: str
    label_en: str
    stage: str
    offset_s: float
    duration_s: float
    set_index: int | None = None
    side: str | None = None


@dataclass(frozen=True)
class TimelineMarker:
    offset_s: float  # from t0
    kind: str
    stage: str
    label: str


@dataclass(frozen=True)
class TimelineRow:
    entry: TimelineEntry
    status: str  # pending | active | done
    progress: float  # 0..1, meaningful when status == "active"
    markers: tuple[TimelineMarker, ...] = ()


def plan_timeline(config: RoutineConfig) -> tuple[TimelineEntry, ...]:
    entries: list[TimelineEntry] = []
    offset = 0.0
    last = config.sets - 1
    for i, side in enumerate(config.order):
        side_th = _SIDE_TH.get(side, side)
        entries.append(
            TimelineEntry(
                key=f"set{i}_countdown",
                kind="countdown",
                label_th=f"นับถอยหลัง · {side_th}",
                label_en=f"Countdown {i + 1}",
                stage="routine",
                offset_s=offset,
                duration_s=float(config.countdown_s),
                set_index=i,
                side=side,
            )
        )
        offset += float(config.countdown_s)
        entries.append(
            TimelineEntry(
                key=f"set{i}_hold",
                kind="hold",
                label_th=f"ยืดค้าง {int(config.hold_s)} วิ · {side_th}",
                label_en=f"Hold {i + 1} ({side})",
                stage="scoring",
                offset_s=offset,
                duration_s=float(config.hold_s),
                set_index=i,
                side=side,
            )
        )
        offset += float(config.hold_s)
        if i != last:
            entries.append(
                TimelineEntry(
                    key=f"set{i}_transition",
                    kind="transition",
                    label_th="เปลี่ยนข้าง",
                    label_en="Switch sides",
                    stage="voice",
                    offset_s=offset,
                    duration_s=float(config.transition_s),
                    set_index=i,
                    side=config.order[i + 1],
                )
            )
            offset += float(config.transition_s)
    entries.append(
        TimelineEntry(
            key="summary",
            kind="summary",
            label_th="สรุปผล",
            label_en="Summary",
            stage="llm",
            offset_s=offset,
            duration_s=float(config.summary_s),
        )
    )
    return tuple(entries)


def timeline_duration_s(entries: Sequence[TimelineEntry]) -> float:
    if not entries:
        return 0.0
    last = entries[-1]
    return last.offset_s + last.duration_s


def merge_timeline(
    entries: Sequence[TimelineEntry],
    events: Iterable,
    t0: float,
    now: float,
) -> tuple[TimelineRow, ...]:
    """Fold the live event stream onto the planned strip.

    `t0` is the monotonic timestamp of the first countdown; `now` is the current
    monotonic time. Events carry absolute `ts`, so marker offsets are `ts - t0`.
    """
    elapsed = now - t0
    marks = [
        TimelineMarker(
            offset_s=ev.ts - t0,
            kind=ev.kind,
            stage=ev.stage,
            label=ev.message,
        )
        for ev in events
        if ev.kind in MARKER_KINDS
    ]

    rows: list[TimelineRow] = []
    for e in entries:
        start, end = e.offset_s, e.offset_s + e.duration_s
        if elapsed >= end:
            status, progress = "done", 1.0
        elif elapsed >= start:
            status = "active"
            progress = (
                (elapsed - start) / e.duration_s if e.duration_s > 0 else 1.0
            )
        else:
            status, progress = "pending", 0.0
        own = tuple(m for m in marks if start <= m.offset_s < end)
        rows.append(
            TimelineRow(
                entry=e,
                status=status,
                progress=max(0.0, min(1.0, progress)),
                markers=own,
            )
        )
    return tuple(rows)
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/engine/test_timeline.py -q`
Expected: PASS (9 tests).

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/engine/timeline.py tests/engine/test_timeline.py
git commit -m "feat(engine): planned-vs-actual routine timeline"
```

---

### Task 5: Engine snapshot types and metric history

**Files:**
- Create: `src/engine/state.py`
- Test: `tests/engine/test_state.py`

**Interfaces:**
- Consumes: `analysis.types.RuleViolation`, `engine.audio_archive.AudioClip` (imported lazily via `TYPE_CHECKING` to avoid a cycle — Task 6 creates it; until then the annotation is a string).
- Produces (all frozen dataclasses, all with defaults so `EngineSnapshot.empty()` works):
  - `LoadStep(name, status, detail)` — `status ∈ {"pending","loading","ok","failed"}`.
  - `CameraStage`, `PoseStage`, `ScoringStage`, `LLMStage`, `VoiceStage`, `RoutineStage`.
  - `EngineSnapshot(status, loading, error, elapsed_s, camera, pose, scoring, llm, voice, routine, last_event_seq, seq)` with `EngineSnapshot.empty() -> EngineSnapshot`. `status ∈ {"idle","loading","ready","running","finished","error"}`.
  - `MetricSeries(maxlen=4000)` with `append(t, tilt_deg, target_deg, tolerance_deg, in_target, set_index, score)`, `rows() -> list[MetricRow]`, `to_csv(path)`, `__len__`.
  Every UI component reads one of these sub-snapshots and nothing else.

- [ ] **Step 1: Write the failing test**

Create `tests/engine/test_state.py`:

```python
import csv
import dataclasses

import pytest

from analysis.types import RuleViolation
from engine.state import (
    CameraStage,
    EngineSnapshot,
    LoadStep,
    MetricSeries,
    ScoringStage,
)


def test_empty_snapshot_is_idle_and_fully_populated():
    snap = EngineSnapshot.empty()
    assert snap.status == "idle"
    assert snap.camera.connected is False
    assert snap.pose.ok is False
    assert snap.scoring.in_target is False
    assert snap.llm.submits == 0
    assert snap.voice.clips == ()
    assert snap.routine.phase == "setup"


def test_snapshots_are_immutable():
    snap = EngineSnapshot.empty()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.status = "running"  # type: ignore[misc]


def test_camera_stage_carries_jpeg_bytes_not_arrays():
    cam = CameraStage(source="webcam", connected=True, jpeg=b"\xff\xd8ff")
    assert isinstance(cam.jpeg, bytes)


def test_scoring_stage_holds_violations():
    s = ScoringStage(
        violations=(RuleViolation("head_lateral_tilt", 0.4, "เอียงคอเพิ่ม"),)
    )
    assert s.violations[0].detail_th == "เอียงคอเพิ่ม"


def test_load_step_defaults_to_pending():
    assert LoadStep(name="pose2d").status == "pending"


def test_metric_series_appends_and_reports_rows():
    m = MetricSeries()
    m.append(0.0, -12.0, -35.0, 10.0, False, 0, 40)
    m.append(0.5, -34.0, -35.0, 10.0, True, 0, 55)
    assert len(m) == 2
    assert m.rows()[-1].in_target is True
    assert m.rows()[-1].tilt_deg == -34.0


def test_metric_series_is_bounded():
    m = MetricSeries(maxlen=3)
    for i in range(10):
        m.append(float(i), 0.0, -35.0, 10.0, False, 0, 0)
    assert len(m) == 3
    assert m.rows()[0].t == 7.0


def test_metric_series_writes_csv(tmp_path):
    m = MetricSeries()
    m.append(1.25, -34.0, -35.0, 10.0, True, 1, 72)
    path = tmp_path / "metrics.csv"
    m.to_csv(path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows[0]["tilt_deg"] == "-34.0"
    assert rows[0]["in_target"] == "True"
    assert rows[0]["set_index"] == "1"
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `uv run pytest tests/engine/test_state.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.state'`.

- [ ] **Step 3: Write the implementation**

Create `src/engine/state.py`:

```python
"""Immutable state published by PipelineEngine, one sub-snapshot per UI stage.

The UI thread only ever reads these objects; it must never touch pipeline
internals. Frames cross this boundary as pre-encoded JPEG bytes so the UI never
imports OpenCV.
"""

from __future__ import annotations

import csv
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

from analysis.types import RuleViolation

if TYPE_CHECKING:  # pragma: no cover - typing only
    from engine.audio_archive import AudioClip


@dataclass(frozen=True)
class LoadStep:
    name: str
    status: str = "pending"  # pending | loading | ok | failed
    detail: str = ""


@dataclass(frozen=True)
class CameraStage:
    source: str = "webcam"
    url: Optional[str] = None
    connected: bool = False
    frame_w: int = 0
    frame_h: int = 0
    fps: float = 0.0
    frame_seq: int = 0
    jpeg: Optional[bytes] = None


# eq=False: the ndarray fields would make the generated __eq__/__hash__ raise
# ("truth value of an array is ambiguous"); identity comparison is all we need.
@dataclass(frozen=True, eq=False)
class PoseStage:
    ok: bool = False
    keypoints: Optional[np.ndarray] = None  # (17, 2) COCO-17, frame pixels
    scores: Optional[np.ndarray] = None  # (17,)
    mean_score: float = 0.0
    view: str = "unknown"
    view_ok: bool = False
    infer_ms: float = 0.0
    overlay_jpeg: Optional[bytes] = None
    rig_3d: Optional[np.ndarray] = None  # (17, 3) H36M-17, visualization only
    rig_conf: Optional[np.ndarray] = None  # (17,)
    lift_ms: float = 0.0


@dataclass(frozen=True)
class ScoringStage:
    exercise_name: Optional[str] = None
    exercise_th: str = ""
    side: Optional[str] = None
    measured_deg: float = float("nan")
    target_deg: Optional[float] = None
    tolerance_deg: Optional[float] = None
    baseline_tilt_deg: Optional[float] = None
    in_target: bool = False
    violations: tuple[RuleViolation, ...] = ()
    set_index: int = 0
    in_target_ms: int = 0
    drift_count: int = 0
    live_score: int = 0
    live_components: dict = field(default_factory=dict)
    set_scores: tuple[int, ...] = ()


@dataclass(frozen=True)
class LLMStage:
    model: str = "Qwen3.5-4B mxfp4"
    submits: int = 0
    results: int = 0
    busy: bool = False
    last_kind: Optional[str] = None  # "live" | "summary"
    last_prompt: str = ""
    last_text: str = ""
    last_latency_ms: float = 0.0


@dataclass(frozen=True)
class VoiceStage:
    engine: str = "voxcpm"
    speaking: bool = False
    last_clip: Optional["AudioClip"] = None
    clips: tuple = ()


@dataclass(frozen=True)
class RoutineStage:
    phase: str = "setup"
    set_index: int = 0
    sets_total: int = 4
    side: Optional[str] = None
    next_side: Optional[str] = None
    position_progress: float = 0.0
    countdown_value: int = 3
    hold_elapsed_s: float = 0.0
    hold_remaining_s: float = 0.0
    t0: Optional[float] = None  # monotonic ts of the first countdown
    summary_text: str = ""


# eq=False for the same reason as PoseStage (it embeds one).
@dataclass(frozen=True, eq=False)
class EngineSnapshot:
    status: str = "idle"  # idle|loading|ready|running|finished|error
    loading: tuple[LoadStep, ...] = ()
    error: Optional[str] = None
    elapsed_s: float = 0.0
    camera: CameraStage = field(default_factory=CameraStage)
    pose: PoseStage = field(default_factory=PoseStage)
    scoring: ScoringStage = field(default_factory=ScoringStage)
    llm: LLMStage = field(default_factory=LLMStage)
    voice: VoiceStage = field(default_factory=VoiceStage)
    routine: RoutineStage = field(default_factory=RoutineStage)
    last_event_seq: int = 0
    seq: int = 0

    @staticmethod
    def empty() -> "EngineSnapshot":
        return EngineSnapshot()


@dataclass(frozen=True)
class MetricRow:
    t: float
    tilt_deg: float
    target_deg: float
    tolerance_deg: float
    in_target: bool
    set_index: int
    score: int


class MetricSeries:
    """Bounded ring buffer of per-frame scoring metrics, for the Log page chart
    and the metrics.csv artifact."""

    def __init__(self, maxlen: int = 4000):
        self._lock = threading.Lock()
        self._rows: deque[MetricRow] = deque(maxlen=maxlen)

    def append(
        self,
        t: float,
        tilt_deg: float,
        target_deg: float,
        tolerance_deg: float,
        in_target: bool,
        set_index: int,
        score: int,
    ) -> None:
        """Record one frame. Callers pass floats — use ``float("nan")`` for an
        unknown tilt/target/tolerance, never ``None`` — so ``to_csv`` stays
        well-defined (NaN serializes as ``nan``; None would not round-trip)."""
        with self._lock:
            self._rows.append(
                MetricRow(
                    t=t,
                    tilt_deg=tilt_deg,
                    target_deg=target_deg,
                    tolerance_deg=tolerance_deg,
                    in_target=in_target,
                    set_index=set_index,
                    score=score,
                )
            )

    def rows(self) -> list[MetricRow]:
        with self._lock:
            return list(self._rows)

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)

    def to_csv(self, path: Path) -> None:
        rows = self.rows()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "t",
                    "tilt_deg",
                    "target_deg",
                    "tolerance_deg",
                    "in_target",
                    "set_index",
                    "score",
                ]
            )
            for r in rows:
                writer.writerow(
                    [
                        r.t,
                        r.tilt_deg,
                        r.target_deg,
                        r.tolerance_deg,
                        r.in_target,
                        r.set_index,
                        r.score,
                    ]
                )
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/engine/test_state.py -q`
Expected: PASS (8 tests).

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/engine/state.py tests/engine/test_state.py
git commit -m "feat(engine): immutable stage snapshots + metric ring buffer"
```

---

### Task 6: Session directory and MP3 audio archive

**Files:**
- Create: `src/engine/session.py`, `src/engine/audio_archive.py`
- Test: `tests/engine/test_session.py`, `tests/engine/test_audio_archive.py`

**Interfaces:**
- Consumes: nothing from earlier engine tasks.
- Produces:
  - `SessionPaths(root: Path, session_id: str)` with properties `audio_dir`, `events_path`, `metrics_path`, `manifest_path`; classmethod `create(runs_dir: Path, session_id: str | None = None, now: datetime | None = None) -> SessionPaths`; `write_manifest(data: dict) -> None`; `read_manifest() -> dict`; staticmethod `list_sessions(runs_dir: Path) -> list[SessionPaths]` (newest first).
  - `AudioClip(clip_id, kind, text, path, ts, duration_s, fmt)` — frozen, `.to_dict()`, `.resolve(audio_dir) -> Path`. `path` is the file name **relative to the session's `audio/` dir** (e.g. `0002_coach.mp3`) so a `runs/` folder stays portable; every consumer joins with `audio_dir` via `resolve()`.
  - `ffmpeg_exe() -> str | None`; `encode_mp3(src: Path, dst: Path, bitrate: str = "96k") -> bool`.
  - `AudioArchive(audio_dir: Path, encoder=encode_mp3)` with `save(audio: bytes, suffix: str, kind: str, text: str, ts: float, slug: str | None = None) -> AudioClip`, `clips() -> tuple[AudioClip, ...]`, `write_index() -> None`, staticmethod `load_index(audio_dir) -> tuple[AudioClip, ...]`. File names are ASCII: `NNNN_<kind>[_<slug>].<fmt>` — `slug` (the cue key, e.g. `count_3`) wins when given; otherwise an ASCII-alnum slug is derived from `text`, and Thai text (no ASCII survives) yields plain `NNNN_<kind>.mp3`.
  Task 8 calls `AudioArchive.save` from the `TTSWorker.on_clip` hook; Task 12 and Task 14 render `clips()` and open files via `clip.resolve(session.audio_dir)`.
- Note: cue clips are synthesized by `TTSWorker.precache()` before the routine's `t0`; Task 8 must emit `TTS_CUE`/`TTS_SPEAK` events at *play* time (player hook), not from `on_clip`, or `merge_timeline` drops the markers (`offset_s < 0`). `AudioClip.ts` for precached cues is the synthesis time and is not used for timeline placement.

- [ ] **Step 1: Write the failing session test**

Create `tests/engine/test_session.py`:

```python
import json
from datetime import datetime

from engine.session import SessionPaths


def test_create_builds_the_run_layout(tmp_path):
    s = SessionPaths.create(tmp_path, now=datetime(2026, 8, 23, 14, 5, 12))
    assert s.session_id == "2026-08-23T14-05-12"
    assert s.root == tmp_path / "2026-08-23T14-05-12"
    assert s.audio_dir.is_dir()
    assert s.events_path.name == "events.jsonl"
    assert s.metrics_path.name == "metrics.csv"


def test_explicit_session_id_wins(tmp_path):
    s = SessionPaths.create(tmp_path, session_id="rehearsal")
    assert s.session_id == "rehearsal"
    assert (tmp_path / "rehearsal" / "audio").is_dir()


def test_manifest_round_trips(tmp_path):
    s = SessionPaths.create(tmp_path, session_id="run1")
    s.write_manifest({"exercise": "neck_stretch", "score": 87})
    assert s.read_manifest()["score"] == 87
    assert json.loads(s.manifest_path.read_text(encoding="utf-8"))["exercise"] == (
        "neck_stretch"
    )


def test_read_manifest_returns_empty_dict_when_absent(tmp_path):
    s = SessionPaths.create(tmp_path, session_id="run1")
    assert s.read_manifest() == {}


def test_list_sessions_is_newest_first_and_skips_non_sessions(tmp_path):
    SessionPaths.create(tmp_path, session_id="2026-08-23T10-00-00")
    SessionPaths.create(tmp_path, session_id="2026-08-23T12-00-00")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    ids = [s.session_id for s in SessionPaths.list_sessions(tmp_path)]
    assert ids == ["2026-08-23T12-00-00", "2026-08-23T10-00-00"]


def test_list_sessions_on_missing_dir_is_empty(tmp_path):
    assert SessionPaths.list_sessions(tmp_path / "nope") == []
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `uv run pytest tests/engine/test_session.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.session'`.

- [ ] **Step 3: Implement `session.py`**

Create `src/engine/session.py`:

```python
"""Per-run artifact directory.

Every session writes a self-describing folder under `runs/` so a demo can be
reviewed (and replayed by the Log page) after the fact:

    runs/2026-08-23T14-05-12/
      manifest.json   events.jsonl   metrics.csv   audio/
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

_ID_FORMAT = "%Y-%m-%dT%H-%M-%S"


@dataclass(frozen=True)
class SessionPaths:
    root: Path
    session_id: str

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def events_path(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.root / "metrics.csv"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @classmethod
    def create(
        cls,
        runs_dir: Path | str,
        session_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> "SessionPaths":
        """`now` is injectable so tests get a deterministic session id."""
        sid = session_id or (now or datetime.now()).strftime(_ID_FORMAT)
        root = Path(runs_dir) / sid
        (root / "audio").mkdir(parents=True, exist_ok=True)
        return cls(root=root, session_id=sid)

    def write_manifest(self, data: dict) -> None:
        self.manifest_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def read_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def list_sessions(runs_dir: Path | str) -> list["SessionPaths"]:
        """Every session directory under `runs_dir`, newest id first."""
        base = Path(runs_dir)
        if not base.is_dir():
            return []
        found = [
            SessionPaths(root=p, session_id=p.name)
            for p in base.iterdir()
            if p.is_dir() and (p / "audio").is_dir()
        ]
        return sorted(found, key=lambda s: s.session_id, reverse=True)
```

- [ ] **Step 4: Run the session tests**

Run: `uv run pytest tests/engine/test_session.py -q`
Expected: PASS (6 tests).

- [ ] **Step 5: Write the failing audio-archive test**

Create `tests/engine/test_audio_archive.py`:

```python
import io
import json
import wave
from pathlib import Path

from engine.audio_archive import AudioArchive, AudioClip


def _wav_bytes(seconds: float = 0.5, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _fake_encoder_ok(src, dst, bitrate="96k"):
    dst.write_bytes(b"ID3fake-mp3")
    return True


def _fake_encoder_missing(src, dst, bitrate="96k"):
    return False


def test_save_writes_mp3_and_returns_clip(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    clip = archive.save(_wav_bytes(), ".wav", "coach", "เอียงคอเพิ่ม", ts=12.5)
    assert clip.fmt == "mp3"
    assert clip.path == "0001_coach.mp3"  # Thai text -> no ASCII slug survives
    assert clip.resolve(tmp_path).exists()
    assert clip.kind == "coach"
    assert clip.text == "เอียงคอเพิ่ม"


def test_clip_ids_are_sequential_and_zero_padded(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    a = archive.save(_wav_bytes(), ".wav", "cue", "สาม", ts=0.0)
    b = archive.save(_wav_bytes(), ".wav", "cue", "สอง", ts=1.0)
    assert (a.clip_id, b.clip_id) == ("0001", "0002")


def test_explicit_slug_wins_and_text_slug_is_ascii_only(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    cue = archive.save(_wav_bytes(), ".wav", "cue", "สาม", ts=0.0, slug="count_3")
    assert cue.path == "0001_cue_count_3.mp3"
    mixed = archive.save(_wav_bytes(), ".wav", "coach", "ดีมาก  Set 2!", ts=1.0)
    assert mixed.path == "0002_coach_Set_2.mp3"


def test_duration_is_read_from_the_wav_header(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    clip = archive.save(_wav_bytes(seconds=0.75), ".wav", "coach", "x", ts=0.0)
    assert abs(clip.duration_s - 0.75) < 0.01


def test_falls_back_to_the_source_format_when_encoding_fails(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_missing)
    clip = archive.save(_wav_bytes(), ".wav", "coach", "x", ts=0.0)
    assert clip.fmt == "wav"
    assert clip.path.endswith(".wav")


def test_non_wav_source_keeps_duration_zero_but_still_archives(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_missing)
    clip = archive.save(b"FORMxxxxAIFF", ".aiff", "cue", "หนึ่ง", ts=0.0)
    assert clip.fmt == "aiff"
    assert clip.duration_s == 0.0


def test_write_index_round_trips(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    archive.save(_wav_bytes(), ".wav", "cue", "สาม", ts=0.0)
    archive.save(_wav_bytes(), ".wav", "coach", "ดีมาก", ts=3.0)
    archive.write_index()
    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert [c["kind"] for c in data] == ["cue", "coach"]
    assert data[0]["path"] == "0001_cue.mp3"  # relative to audio_dir, not absolute
    loaded = AudioArchive.load_index(tmp_path)
    assert [c.text for c in loaded] == ["สาม", "ดีมาก"]
    assert isinstance(loaded[0], AudioClip)
    assert not Path(loaded[0].path).is_absolute()
    assert all(c.resolve(tmp_path).exists() for c in loaded)


def test_load_index_on_missing_file_is_empty(tmp_path):
    assert AudioArchive.load_index(tmp_path) == ()
```

- [ ] **Step 6: Run it and confirm it fails**

Run: `uv run pytest tests/engine/test_audio_archive.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.audio_archive'`.

- [ ] **Step 7: Implement `audio_archive.py`**

Create `src/engine/audio_archive.py`:

```python
"""Archive every synthesized utterance as a replayable file.

The demo speaks through the laptop's speakers (TTSWorker -> afplay); this module
additionally persists each clip so the dashboard can list and replay them, and
so a run can be debugged after the fact. MP3 is preferred (small, plays
everywhere); if no ffmpeg is reachable the original WAV/AIFF is kept — st.audio
plays those too, so the replay list never disappears.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class AudioClip:
    clip_id: str
    kind: str  # cue | coach | summary
    text: str
    path: str  # file name relative to the session's audio dir (see resolve())
    ts: float  # monotonic timestamp of synthesis (not playback)
    duration_s: float
    fmt: str  # mp3 | wav | aiff

    def resolve(self, audio_dir: Path | str) -> Path:
        """Absolute location of the file. `path` is stored relative so a
        `runs/<session>/` folder can be moved or zipped; consumers must join."""
        return Path(audio_dir) / self.path

    def to_dict(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "kind": self.kind,
            "text": self.text,
            "path": self.path,
            "ts": self.ts,
            "duration_s": self.duration_s,
            "fmt": self.fmt,
        }


def ffmpeg_exe() -> Optional[str]:
    """PATH ffmpeg first (fastest, usually a real build), then the wheel-bundled
    static binary from imageio-ffmpeg. None if neither is available."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def encode_mp3(src: Path, dst: Path, bitrate: str = "96k") -> bool:
    """Transcode `src` to MP3 at `dst`. Returns False if no encoder is available
    or ffmpeg failed — the caller then keeps the original format."""
    exe = ffmpeg_exe()
    if exe is None:
        return False
    try:
        subprocess.run(
            [exe, "-y", "-loglevel", "error", "-i", str(src), "-b:a", bitrate, str(dst)],
            check=True,
            capture_output=True,
        )
    except Exception:
        return False
    return dst.exists() and dst.stat().st_size > 0


def _wav_duration_s(audio: bytes) -> float:
    """Duration from a WAV header; 0.0 for anything else (AIFF, mp3)."""
    with contextlib.suppress(Exception):
        with wave.open(io.BytesIO(audio), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())
    return 0.0


def _slug(kind: str, text: str, limit: int = 24) -> str:
    """ASCII-only file stem tail. Thai combining marks are not `isalnum()`, so a
    Thai phrase would be mangled into underscores; instead keep only ASCII
    alphanumerics, collapse everything else to a single `_`, and fall back to
    the bare kind (-> `NNNN_coach.mp3`) when nothing survives."""
    out: list[str] = []
    for c in text.strip():
        if c.isascii() and c.isalnum():
            out.append(c)
        elif out and out[-1] != "_":
            out.append("_")
    tail = "".join(out)[:limit].strip("_")
    return f"{kind}_{tail}" if tail else kind


class AudioArchive:
    """Sequentially-numbered clip store for one session. Thread-safe: the TTS
    worker thread calls save() while the UI thread reads clips()."""

    def __init__(
        self,
        audio_dir: Path | str,
        encoder: Callable[[Path, Path, str], bool] = encode_mp3,
    ):
        self.audio_dir = Path(audio_dir)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self._encoder = encoder
        self._lock = threading.Lock()
        self._clips: list[AudioClip] = []
        self._counter = 0

    def save(
        self,
        audio: bytes,
        suffix: str,
        kind: str,
        text: str,
        ts: float,
        slug: Optional[str] = None,
    ) -> AudioClip:
        """`slug` (e.g. the cue key `count_3`) overrides the text-derived slug,
        giving stable names like `0001_cue_count_3.mp3`."""
        with self._lock:
            self._counter += 1
            clip_id = f"{self._counter:04d}"

        tail = _slug(kind, slug) if slug else _slug(kind, text)
        stem = f"{clip_id}_{tail}"
        src_path = self.audio_dir / f"{stem}{suffix}"
        src_path.write_bytes(audio)

        mp3_path = self.audio_dir / f"{stem}.mp3"
        if suffix != ".mp3" and self._encoder(src_path, mp3_path, "96k"):
            src_path.unlink(missing_ok=True)
            final, fmt = mp3_path, "mp3"
        else:
            final, fmt = src_path, suffix.lstrip(".")

        clip = AudioClip(
            clip_id=clip_id,
            kind=kind,
            text=text,
            path=final.name,  # relative to self.audio_dir; see AudioClip.resolve
            ts=ts,
            duration_s=_wav_duration_s(audio),
            fmt=fmt,
        )
        with self._lock:
            self._clips.append(clip)
        return clip

    def clips(self) -> tuple[AudioClip, ...]:
        with self._lock:
            return tuple(self._clips)

    def write_index(self) -> None:
        payload = [c.to_dict() for c in self.clips()]
        (self.audio_dir / "index.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def load_index(audio_dir: Path | str) -> tuple[AudioClip, ...]:
        path = Path(audio_dir) / "index.json"
        if not path.exists():
            return ()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return tuple(AudioClip(**item) for item in raw)
```

- [ ] **Step 8: Run both test files**

Run: `uv run pytest tests/engine -q`
Expected: PASS (all engine tests so far: 38).

- [ ] **Step 9: Verify real MP3 encoding once, by hand**

Run:
```bash
uv run python - <<'PY'
from pathlib import Path
import io, wave
from engine.audio_archive import AudioArchive, ffmpeg_exe
print("ffmpeg:", ffmpeg_exe())
buf = io.BytesIO()
with wave.open(buf, "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
    wf.writeframes(b"\x00\x00" * 24000)
a = AudioArchive("runs/_audio_check")
clip = a.save(buf.getvalue(), ".wav", "coach", "ทดสอบเสียง", ts=0.0)
print(clip, clip.resolve(a.audio_dir).exists())
PY
rm -rf runs/_audio_check
```
Expected: `ffmpeg:` prints a path, and the clip has `fmt='mp3'`, `path='0001_coach.mp3'`,
and `True` for the resolved file. If `fmt='wav'`, ffmpeg is unreachable — note it
and continue; the fallback is intentional. (`runs/` is gitignored in Step 10.)

Note: `src/engine/state.py` needs `PYTHONPATH=src`, which `uv run` picks up from
`pytest`'s config only during tests. For ad-hoc scripts prefix with
`PYTHONPATH=src`.

- [ ] **Step 10: Ignore run artifacts**

Append to `.gitignore`:
```
# Demo session artifacts (events, metrics, audio clips)
/runs/
```

- [ ] **Step 11: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/engine tests/engine .gitignore
git commit -m "feat(engine): session directories + MP3 audio archive"
```

---

## Phase 2 — Engine runtime

### Task 7: Pose overlay + JPEG encoding

**Files:**
- Create: `src/engine/overlay.py`, `src/engine/encode.py`
- Test: `tests/engine/test_overlay.py`, `tests/engine/test_encode.py`

**Interfaces:**
- Consumes: `analysis.angles` index constants.
- Produces:
  - `overlay.SKELETON: list[tuple[int, int]]` — COCO-17 bone pairs (moved here from `render.py`, which Task 15 deletes).
  - `overlay.draw_pose_overlay(frame_bgr, kps, scores, threshold=0.3, mirror=True) -> np.ndarray` — returns a **new** BGR array; never mutates the input.
  - `overlay.h36m_joint_confidences(scores) -> np.ndarray` — (17,) H36M confidences (moved from `screens.py`).
  - `overlay.H36M_BONES: list[tuple[int, int]]` — for the plotly rig in Task 11.
  - `encode.to_jpeg(frame_bgr, max_width=960, quality=72) -> bytes`.
  - `encode.mirror(frame_bgr) -> np.ndarray`.

- [ ] **Step 1: Write the failing tests**

Create `tests/engine/test_overlay.py`:

```python
import numpy as np

from analysis.angles import L_SHOULDER, NOSE, R_SHOULDER
from engine.overlay import (
    H36M_BONES,
    SKELETON,
    draw_pose_overlay,
    h36m_joint_confidences,
)


def _frame():
    return np.zeros((240, 320, 3), dtype=np.uint8)


def _pose():
    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros((17,), dtype=np.float32)
    kps[NOSE] = (160, 60)
    kps[L_SHOULDER] = (120, 110)
    kps[R_SHOULDER] = (200, 110)
    scores[[NOSE, L_SHOULDER, R_SHOULDER]] = 0.9
    return kps, scores


def test_overlay_does_not_mutate_the_input_frame():
    frame = _frame()
    kps, scores = _pose()
    out = draw_pose_overlay(frame, kps, scores)
    assert frame.sum() == 0
    assert out.sum() > 0
    assert out.shape == frame.shape


def test_low_confidence_keypoints_are_not_drawn():
    kps, scores = _pose()
    scores[:] = 0.05
    out = draw_pose_overlay(_frame(), kps, scores)
    assert out.sum() == 0


def test_mirror_flips_the_drawn_geometry_horizontally():
    kps, scores = _pose()
    normal = draw_pose_overlay(_frame(), kps, scores, mirror=False)
    mirrored = draw_pose_overlay(_frame(), kps, scores, mirror=True)
    assert not np.array_equal(normal, mirrored)
    assert np.array_equal(normal, mirrored[:, ::-1])


def test_skeleton_indices_are_within_coco17():
    assert all(0 <= a < 17 and 0 <= b < 17 for a, b in SKELETON)
    assert all(0 <= a < 17 and 0 <= b < 17 for a, b in H36M_BONES)


def test_h36m_confidences_derive_from_coco_scores():
    scores = np.full((17,), 0.8, dtype=np.float32)
    scores[NOSE] = 0.2
    conf = h36m_joint_confidences(scores)
    assert conf.shape == (17,)
    assert conf[9] == np.float32(0.2)  # neck follows the nose
    assert conf[10] == np.float32(0.2)  # head follows the nose
```

Create `tests/engine/test_encode.py`:

```python
import cv2
import numpy as np

from engine.encode import mirror, to_jpeg


def test_to_jpeg_returns_decodable_bytes():
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    data = to_jpeg(frame)
    assert data[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None


def test_to_jpeg_downscales_wide_frames():
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    decoded = cv2.imdecode(
        np.frombuffer(to_jpeg(frame, max_width=640), np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded.shape[1] == 640
    assert decoded.shape[0] == 360


def test_to_jpeg_leaves_small_frames_alone():
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    decoded = cv2.imdecode(
        np.frombuffer(to_jpeg(frame, max_width=640), np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded.shape[:2] == (120, 160)


def test_lower_quality_produces_smaller_payloads():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    assert len(to_jpeg(frame, quality=30)) < len(to_jpeg(frame, quality=95))


def test_mirror_flips_horizontally_without_mutating():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[0, 0] = 255
    out = mirror(frame)
    assert out[0, 3, 0] == 255
    assert frame[0, 3, 0] == 0
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `uv run pytest tests/engine/test_overlay.py tests/engine/test_encode.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.overlay'`.

- [ ] **Step 3: Implement `encode.py`**

Create `src/engine/encode.py`:

```python
"""Frame -> JPEG bytes. The only place the engine turns pixels into something
the UI can consume; the UI never receives an ndarray frame."""

from __future__ import annotations

import cv2
import numpy as np


def mirror(frame_bgr: np.ndarray) -> np.ndarray:
    """Selfie-view horizontal flip (copy, not a view)."""
    return np.ascontiguousarray(frame_bgr[:, ::-1])


def to_jpeg(frame_bgr: np.ndarray, max_width: int = 960, quality: int = 72) -> bytes:
    """Downscale to at most `max_width` and JPEG-encode.

    Runs on the engine thread so the UI thread's only cost is shipping bytes over
    the websocket. 960 px @ q72 is ~50 KB for a webcam frame — comfortable at the
    UI's ~8 Hz video refresh on localhost.
    """
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
```

- [ ] **Step 4: Implement `overlay.py`**

Create `src/engine/overlay.py` — the skeleton drawing is ported from
`screens.draw_skeleton_overlay`, but it draws at the frame's own resolution and
returns a new array instead of mutating a pre-sized canvas:

```python
"""COCO-17 skeleton + tilt-reference overlay, drawn at the frame's own
resolution. Ported from the OpenCV `screens.draw_skeleton_overlay` so the
Streamlit UI shows the same rig the desktop demo did."""

from __future__ import annotations

import cv2
import numpy as np

from analysis.angles import (
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    L_ANKLE,
    R_ANKLE,
)

__all__ = [
    "SKELETON",
    "H36M_BONES",
    "draw_pose_overlay",
    "h36m_joint_confidences",
]

# COCO-17 bones. Public name on purpose: notebooks and CLAUDE.md referred to
# `render.SKELETON`; `render.py` is deleted in Task 15 and `engine.overlay.SKELETON`
# is the replacement (same pairs, same order).
SKELETON = [
    (5, 7),
    (7, 9),  # left arm
    (6, 8),
    (8, 10),  # right arm
    (5, 6),  # shoulders
    (5, 11),
    (6, 12),  # torso
    (11, 12),  # hips
    (11, 13),
    (13, 15),  # left leg
    (12, 14),
    (14, 16),  # right leg
]

# H36M-17 bones, for the 3-D rig plot.
H36M_BONES = [
    (0, 1),
    (1, 2),
    (2, 3),  # right leg
    (0, 4),
    (4, 5),
    (5, 6),  # left leg
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),  # pelvis -> spine -> thorax -> neck -> head
    (8, 11),
    (11, 12),
    (12, 13),  # left arm
    (8, 14),
    (14, 15),
    (15, 16),  # right arm
]

_BONE_BGR = (255, 200, 0)
_JOINT_BGR = (0, 255, 0)
_SHOULDER_BGR = (0, 180, 255)
_TILT_BGR = (60, 60, 255)


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    kps: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.3,
    mirror: bool = True,
) -> np.ndarray:
    """Return a copy of `frame_bgr` with the COCO-17 rig, the shoulder line and
    the mid-shoulder->nose tilt reference drawn on it.

    `kps` are frame-pixel coordinates. `mirror=True` produces the selfie view the
    user expects. The rig is always rasterized on the *unmirrored* frame with the
    raw keypoints and the finished canvas is flipped at the end: cv2.line/circle
    with LINE_AA are not symmetric under pre-mirrored coordinates (the flip of a
    drawing is not the drawing of the flipped coordinates, by up to a pixel), so
    flipping pixels afterwards is the only way to keep geometry and pixels exactly
    aligned with `encode.mirror(frame)`.
    """
    canvas = frame_bgr.copy()
    disp = kps

    for a, b in SKELETON:
        if scores[a] < threshold or scores[b] < threshold:
            continue
        cv2.line(
            canvas,
            (int(disp[a, 0]), int(disp[a, 1])),
            (int(disp[b, 0]), int(disp[b, 1])),
            _BONE_BGR,
            2,
            cv2.LINE_AA,
        )
    for i in range(disp.shape[0]):
        if scores[i] < threshold:
            continue
        cv2.circle(
            canvas, (int(disp[i, 0]), int(disp[i, 1])), 4, _JOINT_BGR, -1, cv2.LINE_AA
        )

    if (
        scores[NOSE] >= threshold
        and scores[L_SHOULDER] >= threshold
        and scores[R_SHOULDER] >= threshold
    ):
        ls, rs, n = disp[L_SHOULDER], disp[R_SHOULDER], disp[NOSE]
        mid = (ls + rs) / 2.0
        cv2.line(
            canvas,
            (int(ls[0]), int(ls[1])),
            (int(rs[0]), int(rs[1])),
            _SHOULDER_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (int(mid[0]), int(mid[1])),
            (int(n[0]), int(n[1])),
            _TILT_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas, (int(mid[0]), int(mid[1])), 5, _SHOULDER_BGR, -1, cv2.LINE_AA
        )
    if mirror:
        canvas = np.ascontiguousarray(canvas[:, ::-1])
    return canvas


def h36m_joint_confidences(scores) -> np.ndarray:
    """Map COCO-17 confidences (17,) to per-H36M-17-joint confidences (17,),
    mirroring the synthesis rules in pose3d.coco17_to_h36m17."""
    out = np.zeros(17, dtype=np.float32)
    out[0] = float(min(scores[L_HIP], scores[R_HIP]))  # pelvis
    out[1] = float(scores[R_HIP])
    out[2] = float(scores[R_KNEE])
    out[3] = float(scores[R_ANKLE])
    out[4] = float(scores[L_HIP])
    out[5] = float(scores[L_KNEE])
    out[6] = float(scores[L_ANKLE])
    out[7] = float(
        min(scores[L_SHOULDER], scores[R_SHOULDER], scores[L_HIP], scores[R_HIP])
    )  # spine
    out[8] = float(min(scores[L_SHOULDER], scores[R_SHOULDER]))  # thorax
    out[9] = float(scores[NOSE])  # neck
    out[10] = float(scores[NOSE])  # head
    out[11] = float(scores[L_SHOULDER])
    out[12] = float(scores[L_ELBOW])
    out[13] = float(scores[L_WRIST])
    out[14] = float(scores[R_SHOULDER])
    out[15] = float(scores[R_ELBOW])
    out[16] = float(scores[R_WRIST])
    return out
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/engine/test_overlay.py tests/engine/test_encode.py -q`
Expected: PASS (10 tests).

- [ ] **Step 6: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/engine tests/engine
git commit -m "feat(engine): pose overlay + JPEG frame encoding"
```

---

### Task 8: The pipeline engine

**Files:**
- Create: `src/engine/engine.py`
- Modify: `src/feedback/tts.py` (add `on_clip` and `player` hooks to `TTSWorker`)
- Modify: `src/engine/__init__.py` (export `EngineHandle`, `EngineConfig`, `PipelineEngine`)
- Test: `tests/engine/test_engine.py`, `tests/office_syndrome/test_tts.py` (extend)

**Interfaces:**
- Consumes: `EventLog`, `EngineSnapshot` + stage dataclasses, `MetricSeries`, `SessionPaths`, `AudioArchive`, `plan_timeline`, `draw_pose_overlay`, `to_jpeg`, plus the existing `RoutineFSM`, `Pose2D`, `calibrate_from_samples`, `score_frame`, `score_hold`, `LLMWorker`, `TTSWorker`, `build_capture`.
- Produces:
  - `EngineHandle` Protocol (in `engine/__init__.py`): `start()`, `begin_routine()`, `stop()`, `snapshot() -> EngineSnapshot`, `events_since(seq) -> list[PipelineEvent]`, `metrics() -> MetricSeries`, `session() -> SessionPaths`, `timeline() -> tuple[TimelineEntry, ...]`, `config` attribute.
  - `EngineConfig(source, url, width, height, tts, tts_timesteps, exercise_key, routine, runs_dir, enable_3d, jpeg_max_width, jpeg_quality, live_submit_interval_s)` — frozen; `validate()` raises `ValueError` when `source == "ip"` and `url` is empty.
  - `EngineDeps(make_capture, make_pose2d, make_pose3d, make_llm, make_tts, audio_player, encoder)` + `default_deps() -> EngineDeps` — the injection seam that lets the integration test run with zero models.
  - `PipelineEngine(config, deps=None, session=None)`.
  - `TTSWorker(tts, on_clip=None, player=None, on_play=None)` — `on_clip(audio: bytes, suffix: str, kind: str, text: str, key: str | None)` fires for every synthesized clip (cues at precache time with their cue `key`, coaching at synthesis time with `key=None`) — the engine only *archives* from it. `player(audio, suffix)` replaces the `afplay` call. `on_play(kind, text, key, started: bool)` fires on the worker thread immediately before (`started=True`) and after (`started=False`) each playback — that is where the engine emits `TTS_CUE` / `TTS_SPEAK` and toggles `VoiceStage.speaking`, because cues are synthesized at precache time (before the routine's t0) and `merge_timeline` drops negative offsets.

- [ ] **Step 1: Write the failing TTSWorker hook tests**

`tests/office_syndrome/test_tts.py` already has a `_FakeTTS` helper (records
`calls`, returns `(b"AUDIO", ".wav")`). Add a `_wait_until` helper next to it:

```python
import time


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False
```

Then append:

```python
def test_precache_reports_every_cue_through_on_clip_with_its_key():
    from feedback.tts import TTSWorker

    seen = []
    worker = TTSWorker(
        _FakeTTS(),
        on_clip=lambda a, s, k, t, key: seen.append((k, t, key)),
        player=lambda a, s: None,
    )
    worker.precache({"count_3": "สาม", "count_2": "สอง"})
    assert sorted(seen) == [("cue", "สอง", "count_2"), ("cue", "สาม", "count_3")]


def test_feedback_synthesis_reports_a_coach_clip_and_plays_it():
    from feedback.tts import TTSWorker

    played, clips, plays = [], [], []
    worker = TTSWorker(
        _FakeTTS(),
        on_clip=lambda a, s, k, t, key: clips.append((k, t, key)),
        player=lambda a, s: played.append(s),
        on_play=lambda k, t, key, started: plays.append((k, t, key, started)),
    )
    worker.start()
    try:
        worker.submit_feedback("เอียงคอเพิ่มอีกนิด")
        _wait_until(lambda: len(plays) == 2, timeout=2.0)
    finally:
        worker.stop()
    assert clips == [("coach", "เอียงคอเพิ่มอีกนิด", None)]
    assert played == [".wav"]
    assert plays == [
        ("coach", "เอียงคอเพิ่มอีกนิด", None, True),
        ("coach", "เอียงคอเพิ่มอีกนิด", None, False),
    ]


def test_cue_playback_reports_kind_text_and_key_at_play_time():
    from feedback.tts import TTSWorker

    plays = []
    worker = TTSWorker(
        _FakeTTS(),
        player=lambda a, s: None,
        on_play=lambda k, t, key, started: plays.append((k, t, key, started)),
    )
    worker.precache({"count_3": "สาม"})
    assert plays == []  # precache synthesizes but does not play
    worker.start()
    try:
        worker.play_cue("count_3")
        _wait_until(lambda: len(plays) == 2, timeout=2.0)
    finally:
        worker.stop()
    assert plays == [("cue", "สาม", "count_3", True), ("cue", "สาม", "count_3", False)]


def test_default_player_is_used_when_none_is_injected():
    from feedback.tts import TTSWorker

    worker = TTSWorker(_FakeTTS())
    assert worker._player is not None
```

- [ ] **Step 2: Run and confirm they fail**

Run: `uv run pytest tests/office_syndrome/test_tts.py -q`
Expected: FAIL — `TypeError: TTSWorker.__init__() got an unexpected keyword argument 'on_clip'`.

- [ ] **Step 3: Add the hooks to `TTSWorker`**

In `src/feedback/tts.py`, the cue cache and queue now carry the cue `key` and
`text` alongside the audio so the play-time hook can name what is being spoken.
Replace the constructor with:

```python
    def __init__(self, tts: SpeechSynthesizer, on_clip=None, player=None, on_play=None):
        """Hooks (all optional, all called on whichever thread synthesizes/plays):

        - `on_clip(audio, suffix, kind, text, key)` fires for every synthesized
          clip (kind is "cue" or "coach"; `key` is the cue key, None for coach) —
          the engine archives replayable MP3s from it.
        - `player(audio, suffix)` replaces the default afplay call; injected by
          tests so the suite stays silent.
        - `on_play(kind, text, key, started)` fires right before (True) and right
          after (False) each playback — the only place that knows *when* a cue
          is actually spoken, since cues are synthesized long before they play.
        """
        self._tts = tts
        self._on_clip = on_clip
        self._player = player or self._afplay
        self._on_play = on_play
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        # key -> (audio, suffix, text)
        self._cue_cache: dict[str, tuple[bytes, str, str]] = {}
        # (key, audio, suffix, text)
        self._cue_queue: list[tuple[str, bytes, str, str]] = []
        self._pending_feedback_text: Optional[str] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
```

In `precache`, keep the text and report each cue with its key:
```python
        for key, text in phrases.items():
            audio, suffix = self._tts.synthesize(text)
            self._cue_cache[key] = (audio, suffix, text)
            if self._on_clip is not None:
                self._on_clip(audio, suffix, "cue", text, key)
```

In `play_cue`, enqueue the key with the clip:
```python
    def play_cue(self, key: str) -> None:
        with self._cv:
            clip = self._cue_cache.get(key)
            if clip is not None:
                self._cue_queue.append((key, clip[0], clip[1], clip[2]))
                self._cv.notify()
```

In `_loop`, unpack the richer queue entry and report coach clips after synthesis
succeeds (before the cue-wins check, so a dropped clip is still archived):
```python
            if kind == "cue":
                assert clip is not None
                key, audio, suffix, cue_text = clip
                self._play(audio, suffix, "cue", cue_text, key)
            elif kind == "feedback":
                assert text is not None
                try:
                    audio, suffix = self._tts.synthesize(text)
                except Exception as e:
                    print(f"[tts] feedback synth failed: {e}")
                    continue
                if self._on_clip is not None:
                    self._on_clip(audio, suffix, "coach", text, None)
                # A cue may have arrived during synthesis — it wins; drop this.
                with self._lock:
                    cue_waiting = bool(self._cue_queue)
                if not cue_waiting:
                    self._play(audio, suffix, "coach", text, None)
```

Rename the existing `_play` body to `_afplay` and route playback through the
injected player, bracketed by the `on_play` hook:
```python
    def _play(
        self, audio: bytes, suffix: str, kind: str, text: str, key: Optional[str]
    ) -> None:
        if self._on_play is not None:
            self._on_play(kind, text, key, True)
        try:
            self._player(audio, suffix)
        finally:
            if self._on_play is not None:
                self._on_play(kind, text, key, False)

    @staticmethod
    def _afplay(audio: bytes, suffix: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio)
            path = f.name
        try:
            subprocess.run(["afplay", path], check=False)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
```

The pre-existing tests only check `"count_3" in w._cue_cache` and
`len(w._cue_queue)`, so the richer tuple shapes do not break them.

- [ ] **Step 4: Run the TTS tests**

Run: `uv run pytest tests/office_syndrome/test_tts.py -q`
Expected: PASS, including the pre-existing tests.

- [ ] **Step 5: Write the failing engine integration test**

Create `tests/engine/test_engine.py`:

```python
import threading
import time

import numpy as np

from engine.engine import EngineConfig, EngineDeps, PipelineEngine
from engine.events import EventKind
from engine.session import SessionPaths
from routine import RoutineConfig


class _FakeCapture:
    """Emits a synthetic frame on every read. Every OTHER read repeats the
    previous timestamp (the loop runs faster than a real camera), so the
    engine's frame-dedup branch — "same ts, reuse last kps, skip inference" —
    is exercised rather than silently bypassed."""

    def __init__(self):
        self.started = False
        self.reads = 0
        self._ts = 0.0

    def start(self):
        self.started = True

    def read_latest_with_ts(self, timeout=1.0):
        self.reads += 1
        if self.reads % 2 == 1:
            self._ts = time.monotonic()  # fresh camera frame
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        return frame, self._ts  # duplicate ts on even reads

    def stop(self):
        self.started = False


class _FakePose2D:
    """Returns a front-facing, well-scored pose tilted to the LEFT target.

    Nose at x=110 against shoulders at x=120/200 gives
    head_lateral_tilt_2d ≈ -35.5°, inside NeckStretchLeft's -35 ± 10 window
    (x=130 would be -23.2°, outside it, and the in-target / drift paths would
    never run). The same static pose is also fed to the calibration window; in
    the fast test config POSITIONING lasts 0.1 s, so only a handful of samples
    (< 30) arrive and `calibrate_from_samples` raises `CalibrationError` — the
    engine then falls back to a zero baseline (absolute-angle mode). That is
    deliberate: with a real calibration this static pose would be subtracted as
    the user's neutral and the measured delta would be 0°.
    """

    def __init__(self):
        self.calls = 0

    def infer(self, frame):
        self.calls += 1
        kps = np.zeros((17, 2), dtype=np.float32)
        scores = np.full((17,), 0.9, dtype=np.float32)
        kps[0] = (110, 60)  # nose, offset left of mid-shoulder -> ~-35.5 deg
        kps[3] = (90, 70)  # l_ear
        kps[4] = (170, 70)  # r_ear
        kps[5] = (120, 130)  # l_shoulder
        kps[6] = (200, 130)  # r_shoulder
        kps[11] = (130, 220)  # l_hip
        kps[12] = (190, 220)  # r_hip
        return kps, scores


class _FakeLLM:
    def generate(self, payload, **kwargs):
        return "ทำได้ดีมาก ค้างไว้แบบนี้"

    def warmup(self):
        return None


class _RaisingLLM(_FakeLLM):
    def generate(self, payload, **kwargs):
        raise RuntimeError("boom")


class _FakeTTS:
    def synthesize(self, text):
        return b"RIFFfake", ".wav"


def _deps(**overrides):
    kw = dict(
        make_capture=lambda cfg: _FakeCapture(),
        make_pose2d=lambda: _FakePose2D(),
        make_pose3d=lambda: (None, None, None),
        make_llm=lambda: _FakeLLM(),
        make_tts=lambda cfg: _FakeTTS(),
        audio_player=lambda audio, suffix: None,
        encoder=lambda src, dst, bitrate="96k": False,  # keep wav, skip ffmpeg
    )
    kw.update(overrides)
    return EngineDeps(**kw)


def _wait_ready(engine, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and engine.snapshot().status != "ready":
        time.sleep(0.02)
    assert engine.snapshot().status == "ready", engine.snapshot().error


def _fast_config(tmp_path):
    return EngineConfig(
        runs_dir=tmp_path,
        enable_3d=False,
        live_submit_interval_s=0.05,
        routine=RoutineConfig(
            hold_s=0.3,
            order=("left", "right"),
            position_hold_s=0.1,
            countdown_s=1,
            transition_s=0.1,
            summary_s=0.1,
        ),
    )


def _run_to_completion(engine, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if engine.snapshot().status in ("finished", "error"):
            return engine.snapshot()
        time.sleep(0.02)
    raise AssertionError(f"engine never finished; status={engine.snapshot().status}")


def test_config_rejects_ip_source_without_url():
    try:
        EngineConfig(source="ip", url=None).validate()
    except ValueError as exc:
        assert "url" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError")


def test_engine_reaches_ready_and_reports_load_steps(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "ready":
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.status == "ready"
        assert [s.name for s in snap.loading] == [
            "camera",
            "pose2d",
            "pose3d",
            "llm",
            "tts",
        ]
        assert all(s.status in ("ok", "skipped") for s in snap.loading)
    finally:
        engine.stop()


def test_full_routine_emits_the_expected_event_sequence(tmp_path):
    captures, poses = [], []
    deps = _deps(
        make_capture=lambda cfg: captures.append(_FakeCapture()) or captures[-1],
        make_pose2d=lambda: poses.append(_FakePose2D()) or poses[-1],
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        snap = _run_to_completion(engine)
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.POSITION_OK.value in kinds
        assert kinds.count(EventKind.SET_STARTED.value) == 2
        assert kinds.count(EventKind.SET_COMPLETE.value) == 2
        assert EventKind.SWITCH_SIDES.value in kinds
        assert EventKind.ROUTINE_COMPLETE.value in kinds
        assert len(snap.scoring.set_scores) == 2
        # The fake pose sits inside the LEFT target, so set 0 must have
        # accumulated in-target time (fix 7: -35.5 deg vs -35 +/- 10).
        metrics = engine.metrics()
        assert any(
            r.in_target and r.set_index == 0 for r in metrics.rows()
        ), "no in-target frame was ever recorded for set 0"
        set0 = [e for e in engine.events_since(0)
                if e.kind == EventKind.SET_COMPLETE.value and e.data["set_index"] == 0]
        assert set0 and set0[0].data["in_target_ms"] > 0
        # Frame dedup: every other capture read repeats its timestamp, so
        # inference must run on strictly fewer frames than were read.
        assert poses[0].calls < captures[0].reads
        assert poses[0].calls > 0
    finally:
        engine.stop()


def test_snapshot_carries_jpeg_frames_and_pose_state(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().camera.jpeg is None:
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.camera.jpeg[:2] == b"\xff\xd8"
        assert snap.pose.overlay_jpeg[:2] == b"\xff\xd8"
        assert snap.pose.ok is True
        assert snap.pose.view in ("front", "three_quarter")
    finally:
        engine.stop()


def test_session_artifacts_are_written(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        _run_to_completion(engine)
    finally:
        engine.stop()
    session = engine.session()
    assert session.events_path.stat().st_size > 0
    assert session.metrics_path.exists()
    assert session.read_manifest()["exercise_key"] == "neck_stretch"
    assert (session.audio_dir / "index.json").exists()
    assert len(SessionPaths.list_sessions(tmp_path)) == 1


def test_voice_clips_are_archived_for_cues_and_coaching(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        _run_to_completion(engine)
        kinds = {c.kind for c in engine.snapshot().voice.clips}
    finally:
        engine.stop()
    assert "cue" in kinds


def test_stop_is_idempotent_and_releases_the_capture(tmp_path):
    deps = _deps()
    captures = []
    deps = EngineDeps(
        make_capture=lambda cfg: captures.append(_FakeCapture()) or captures[-1],
        make_pose2d=deps.make_pose2d,
        make_pose3d=deps.make_pose3d,
        make_llm=deps.make_llm,
        make_tts=deps.make_tts,
        audio_player=deps.audio_player,
        encoder=deps.encoder,
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    _wait_ready(engine)
    engine.stop()
    engine.stop()
    assert captures[0].started is False
    # A stopped engine must never spawn a second pipeline.
    engine.start()
    assert engine.snapshot().status != "loading"
    assert engine._thread is None or not engine._thread.is_alive()


def test_stop_during_load_does_not_leak_workers(tmp_path):
    """stop() while a dep loader is still blocking must (a) wait for _load to
    unwind and (b) leave no LLM/TTS worker threads behind — _load() checks
    _running between steps and bails out."""
    release = threading.Event()
    entered = threading.Event()

    def _slow_pose2d():
        entered.set()
        release.wait(timeout=5.0)
        return _FakePose2D()

    llm_made = []
    deps = _deps(
        make_pose2d=_slow_pose2d,
        make_llm=lambda: llm_made.append(_FakeLLM()) or llm_made[-1],
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    assert entered.wait(timeout=5.0)
    assert engine.snapshot().status == "loading"

    stopper = threading.Thread(target=engine.stop)
    stopper.start()
    time.sleep(0.1)
    assert stopper.is_alive()  # stop() blocks while the loader is stuck
    release.set()
    stopper.join(timeout=5.0)
    assert not stopper.is_alive()

    assert llm_made == []  # load aborted before the LLM step
    assert engine._llm_worker is None
    assert engine._tts_worker is None
    assert engine.snapshot().status == "stopped"
    assert not (engine._thread and engine._thread.is_alive())


def test_llm_exception_clears_busy_and_emits_a_result(tmp_path):
    cfg = _fast_config(tmp_path)
    engine = PipelineEngine(cfg, deps=_deps(make_llm=lambda: _RaisingLLM()))
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().llm.results == 0:
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.llm.results >= 1
        assert snap.llm.busy is False
        assert snap.llm.last_text.startswith("[LLM error")
        results = [
            e for e in engine.events_since(0) if e.kind == EventKind.LLM_RESULT.value
        ]
        assert results and results[0].message.startswith("[LLM error")
    finally:
        engine.stop()


def test_tts_events_are_emitted_at_play_time_not_precache_time(tmp_path):
    """Cues are synthesized before t0; the TTS_CUE event must carry the play
    time (elapsed_s >= 0) and the cue key, not the precache time."""
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        # Nothing has been *spoken* yet — only archived.
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.AUDIO_SAVED.value in kinds
        assert EventKind.TTS_CUE.value not in kinds
        engine.begin_routine()
        _run_to_completion(engine)
    finally:
        engine.stop()
    cues = [e for e in engine.events_since(0) if e.kind == EventKind.TTS_CUE.value]
    assert cues
    assert all(c.elapsed_s >= 0 for c in cues)
    # countdown_s=1 in the fast config, so only count_1 is ever spoken.
    assert {c.data["key"] for c in cues} >= {"count_1", "start_left", "done"}
    saved = [
        e for e in engine.events_since(0) if e.kind == EventKind.AUDIO_SAVED.value
    ]
    cue_paths = [e.data["path"] for e in saved if e.data["kind"] == "cue"]
    assert any(p.endswith("_cue_count_3.wav") for p in cue_paths), cue_paths
```

- [ ] **Step 6: Run and confirm they fail**

Run: `uv run pytest tests/engine/test_engine.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.engine'`.

- [ ] **Step 7: Implement `engine.py`**

Create `src/engine/engine.py`:

```python
"""PipelineEngine — the whole neck-stretch pipeline on a daemon thread.

This is `src/app.py`'s loop with every OpenCV GUI call removed and every piece of
state published instead of drawn. It owns the camera, the models, the RoutineFSM,
the scoring accumulation, the LLM worker and the TTS worker; it publishes an
immutable EngineSnapshot, an append-only EventLog and a MetricSeries.

The `EngineDeps` injection seam exists so the whole thing can be exercised in a
test with no weights on disk.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from analysis.angles import L_HIP, L_SHOULDER, NOSE, R_HIP, R_SHOULDER
from analysis.camera_view import classify_view
from analysis.rules_hold import score_frame, score_hold
from analysis.types import HoldAnalysis, HoldState, LiveSnapshot, PoseFrame, RuleViolation
from calibration import BaselinePose, CalibrationError, calibrate_from_samples
from engine.audio_archive import AudioArchive, encode_mp3
from engine.encode import mirror, to_jpeg
from engine.events import (
    STAGE_CAMERA,
    STAGE_LLM,
    STAGE_POSE,
    STAGE_ROUTINE,
    STAGE_SCORING,
    STAGE_SYSTEM,
    STAGE_VOICE,
    EventKind,
    EventLog,
)
from engine.overlay import draw_pose_overlay, h36m_joint_confidences
from engine.session import SessionPaths
from engine.state import (
    CameraStage,
    EngineSnapshot,
    LLMStage,
    LoadStep,
    MetricSeries,
    PoseStage,
    RoutineStage,
    ScoringStage,
    VoiceStage,
)
from engine.timeline import plan_timeline
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight
from feedback.prompt_th import build_hold_summary_prompt, build_live_prompt
from feedback.worker import LLMWorker
from routine import (
    EV_COUNTDOWN,
    EV_POSITION_OK,
    EV_ROUTINE_COMPLETE,
    EV_SET_COMPLETE,
    EV_SET_STARTED,
    EV_SWITCH_SIDES,
    RoutineConfig,
    RoutineFSM,
    RoutinePhase,
)

_REQUIRED_KPS = (NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
_KP_FLOOR = 0.3
_LIFT_INTERVAL_S = 1.0 / 6.0
_FRAME_PERIOD_S = 1.0 / 30.0
_JPEG_INTERVAL_S = 1.0 / 12.0  # UI polls video at ~8 Hz; encoding faster is waste

# Fixed Thai cue phrases, pre-synthesized at startup so they play instantly.
CUE_PHRASES = {
    "count_3": "สาม",
    "count_2": "สอง",
    "count_1": "หนึ่ง",
    "start_left": "เริ่มยืดคอไปทางซ้าย ค่อย ๆ เอียงศีรษะ",
    "start_right": "เริ่มยืดคอไปทางขวา ค่อย ๆ เอียงศีรษะ",
    "switch_left": "เปลี่ยนไปยืดด้านซ้าย",
    "switch_right": "เปลี่ยนไปยืดด้านขวา",
    "done": "เยี่ยมมาก ทำครบทุกเซ็ตแล้ว",
    "face_camera": "กรุณาหันหน้าเข้าหากล้อง",
}

SUPPORTED_EXERCISES = ("neck_stretch",)


@dataclass(frozen=True)
class EngineConfig:
    source: str = "webcam"
    url: Optional[str] = None
    width: int = 1280
    height: int = 720
    tts: str = "voxcpm"
    tts_timesteps: int = 10
    exercise_key: str = "neck_stretch"
    routine: RoutineConfig = field(default_factory=RoutineConfig)
    runs_dir: Path = Path("runs")
    enable_3d: bool = True
    jpeg_max_width: int = 960
    jpeg_quality: int = 72
    live_submit_interval_s: float = 2.5

    def validate(self) -> "EngineConfig":
        if self.source == "ip" and not self.url:
            raise ValueError(
                "source 'ip' requires a url (e.g. http://192.168.1.42:8080/video)"
            )
        if self.exercise_key not in SUPPORTED_EXERCISES:
            raise ValueError(
                f"exercise '{self.exercise_key}' is not implemented yet; "
                f"supported: {', '.join(SUPPORTED_EXERCISES)}"
            )
        return self


@dataclass(frozen=True)
class EngineDeps:
    """Factories for everything heavy. Swapped wholesale in tests."""

    make_capture: Callable[[EngineConfig], object]
    make_pose2d: Callable[[], object]
    make_pose3d: Callable[[], tuple]
    make_llm: Callable[[], object]
    make_tts: Callable[[EngineConfig], object]
    audio_player: Optional[Callable[[bytes, str], None]] = None
    encoder: Callable[..., bool] = encode_mp3


def default_deps() -> EngineDeps:
    """The real pipeline. Imports are deferred so tests never touch the weights."""

    def _capture(cfg: EngineConfig):
        from camera import build_capture

        return build_capture(cfg.source, cfg.url, width=cfg.width, height=cfg.height)

    def _pose2d():
        from pose2d import Pose2D

        return Pose2D()

    def _pose3d():
        try:
            from pose3d import Pose3D, Pose3DBuffer, coco17_to_h36m17

            return Pose3D(), Pose3DBuffer, coco17_to_h36m17
        except Exception:
            return None, None, None

    def _llm():
        from feedback.llm import ThaiCoachLLM

        return ThaiCoachLLM()

    def _tts(cfg: EngineConfig):
        from feedback.tts import GeminiTTS

        if cfg.tts == "gemini":
            return GeminiTTS()
        from feedback.voxcpm_tts import VoxCPMTTS

        tts = VoxCPMTTS(timesteps=cfg.tts_timesteps)
        if not tts.available:
            return GeminiTTS()
        tts.warmup()
        return tts

    return EngineDeps(
        make_capture=_capture,
        make_pose2d=_pose2d,
        make_pose3d=_pose3d,
        make_llm=_llm,
        make_tts=_tts,
    )


class _TimedLLM:
    """Wraps ThaiCoachLLM so the worker thread reports latency + text without
    LLMWorker having to know about events.

    `LLMWorker._loop` swallows exceptions from generate() and stores
    "[LLM error: ...]" as the latest text, so without the except branch below a
    failing model would leave `LLMStage.busy` stuck at True forever. We report
    the same error text through on_result, then re-raise so the worker's own
    handling is unchanged."""

    def __init__(self, llm, on_result):
        self._llm = llm
        self._on_result = on_result

    def generate(self, payload, **kwargs):
        t0 = time.perf_counter()
        try:
            text = self._llm.generate(payload, **kwargs)
        except Exception as e:
            self._on_result(
                payload, f"[LLM error: {e}]", (time.perf_counter() - t0) * 1000.0
            )
            raise
        self._on_result(payload, text, (time.perf_counter() - t0) * 1000.0)
        return text


class PipelineEngine:
    """Owns the pipeline. Call start(), then begin_routine() when the user hits
    Start; read state with snapshot() / events_since() / metrics()."""

    def __init__(
        self,
        config: EngineConfig,
        deps: Optional[EngineDeps] = None,
        session: Optional[SessionPaths] = None,
    ):
        self.config = config.validate()
        self._deps = deps or default_deps()
        self._session = session or SessionPaths.create(config.runs_dir)
        self._events = EventLog(path=self._session.events_path)
        self._metrics = MetricSeries()
        self._archive = AudioArchive(self._session.audio_dir, encoder=self._deps.encoder)
        self._timeline = plan_timeline(config.routine)

        self._lock = threading.Lock()
        self._snapshot = EngineSnapshot.empty()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._start_requested = False
        self._stopped = False

        # Pipeline objects, populated by _load().
        self._cap = None
        self._pose = None
        self._lifter = None
        self._buffer_cls = None
        self._coco_to_h36m = None
        self._llm_worker: Optional[LLMWorker] = None
        self._tts_worker = None
        self._exercises = {"left": NeckStretchLeft(), "right": NeckStretchRight()}

        # Mutable stage state, published under _lock.
        self._load_steps: list[LoadStep] = [
            LoadStep(n) for n in ("camera", "pose2d", "pose3d", "llm", "tts")
        ]
        self._status = "idle"
        self._error: Optional[str] = None
        self._llm_stage = LLMStage()
        self._voice_stage = VoiceStage(engine=config.tts)
        self._snap_seq = 0

    # ---------------------------------------------------------------- public

    def start(self) -> None:
        """Spawn the pipeline thread. One-shot: a stopped engine, or one whose
        thread is still alive, is never restarted — build a new PipelineEngine
        instead. (Re-running would open a second camera + second LLM worker.)"""
        if self._stopped or (self._thread is not None and self._thread.is_alive()):
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="PipelineEngine", daemon=True
        )
        self._thread.start()

    def begin_routine(self) -> None:
        self._start_requested = True

    def stop(self) -> None:
        """Idempotent. Blocks until the pipeline thread has fully unwound —
        including a `_load()` that is mid-way through a slow model load — so
        teardown never races a loader that is about to create a worker."""
        self._running = False
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            while thread.is_alive():
                thread.join(1.0)
        self._teardown()

    def snapshot(self) -> EngineSnapshot:
        with self._lock:
            return self._snapshot

    def events_since(self, seq: int):
        return self._events.since(seq)

    def metrics(self) -> MetricSeries:
        return self._metrics

    def session(self) -> SessionPaths:
        return self._session

    def timeline(self):
        return self._timeline

    def clips(self):
        return self._archive.clips()

    # --------------------------------------------------------------- private

    def _set_step(self, name: str, status: str, detail: str = "") -> None:
        self._load_steps = [
            LoadStep(s.name, status, detail) if s.name == name else s
            for s in self._load_steps
        ]

    def _run(self) -> None:
        try:
            self._load()
        except Exception as exc:  # pragma: no cover - environment dependent
            self._status = "error"
            self._error = str(exc)
            self._events.append(EventKind.ERROR, STAGE_SYSTEM, str(exc))
            self._publish_idle()
            return
        if not self._running:
            return  # stop() arrived during _load(); _aborted() already published
        try:
            self._loop()
        except Exception as exc:  # pragma: no cover - environment dependent
            self._status = "error"
            self._error = str(exc)
            self._events.append(EventKind.ERROR, STAGE_SYSTEM, str(exc))
            self._publish_idle()

    def _aborted(self) -> bool:
        """True once stop() was called mid-load. Each load step checks this so
        a stop during a 30 s model load returns promptly and, crucially, never
        goes on to spawn the LLM/TTS worker threads after teardown ran."""
        if self._running:
            return False
        self._status = "stopped"
        self._publish_idle()
        return True

    def _load(self) -> None:
        self._status = "loading"
        self._publish_idle()

        self._set_step("camera", "loading")
        self._publish_idle()
        self._cap = self._deps.make_capture(self.config)
        self._cap.start()
        self._set_step("camera", "ok", self.config.url or "device 0")
        self._events.append(
            EventKind.CAMERA_CONNECTED, STAGE_CAMERA, self.config.source
        )
        self._publish_idle()
        if self._aborted():
            return

        self._set_step("pose2d", "loading")
        self._publish_idle()
        self._pose = self._deps.make_pose2d()
        self._set_step("pose2d", "ok", "RTMPose-m + YOLOX-m (CoreML)")
        self._publish_idle()
        if self._aborted():
            return

        self._set_step("pose3d", "loading")
        self._publish_idle()
        if self.config.enable_3d:
            self._lifter, self._buffer_cls, self._coco_to_h36m = (
                self._deps.make_pose3d()
            )
            if self._lifter is None:
                self._set_step("pose3d", "failed", "MotionBERT unavailable")
            else:
                self._set_step("pose3d", "ok", "MotionBERT-Lite (visualization only)")
        else:
            self._set_step("pose3d", "skipped", "disabled")
        self._publish_idle()
        if self._aborted():
            return

        self._set_step("llm", "loading")
        self._publish_idle()
        llm = self._deps.make_llm()
        llm.warmup()
        if self._aborted():
            return
        self._llm_worker = LLMWorker(_TimedLLM(llm, self._on_llm_result))
        self._llm_worker.start()
        self._set_step("llm", "ok", "Qwen3.5-4B mxfp4")
        self._publish_idle()
        if self._aborted():
            return

        self._set_step("tts", "loading")
        self._publish_idle()
        from feedback.tts import TTSWorker

        tts_worker = TTSWorker(
            self._deps.make_tts(self.config),
            on_clip=self._on_clip,
            player=self._deps.audio_player,
            on_play=self._on_play,
        )
        tts_worker.precache(CUE_PHRASES)
        if self._aborted():
            return
        self._tts_worker = tts_worker
        self._tts_worker.start()
        self._set_step("tts", "ok", self.config.tts)

        self._status = "ready"
        self._events.append(EventKind.MODEL_LOADED, STAGE_SYSTEM, "all models ready")
        self._publish_idle()

    def _on_llm_result(self, payload, text: str, latency_ms: float) -> None:
        kind = "summary" if isinstance(payload, HoldAnalysis) else "live"
        with self._lock:
            self._llm_stage = replace(
                self._llm_stage,
                results=self._llm_stage.results + 1,
                busy=False,
                last_kind=kind,
                last_text=text,
                last_latency_ms=latency_ms,
            )
        self._events.append(
            EventKind.LLM_RESULT,
            STAGE_LLM,
            text,
            data={"kind": kind, "latency_ms": round(latency_ms, 1)},
        )

    def _on_clip(
        self, audio: bytes, suffix: str, kind: str, text: str, key: Optional[str]
    ) -> None:
        """TTSWorker synthesis hook: archive only. Cues arrive here at precache
        time (before t0), so this must NOT emit TTS_CUE/TTS_SPEAK — those are
        play-time facts and live in _on_play. Cue files are named after their
        key (`0001_cue_count_3.mp3`) instead of a Thai-text slug."""
        clip = self._archive.save(
            audio, suffix, kind, text, ts=time.monotonic(), slug=key
        )
        with self._lock:
            self._voice_stage = replace(
                self._voice_stage, last_clip=clip, clips=self._archive.clips()
            )
        self._events.append(
            EventKind.AUDIO_SAVED,
            STAGE_VOICE,
            text,
            data={"clip_id": clip.clip_id, "kind": kind, "key": key, "path": clip.path},
        )

    def _on_play(self, kind: str, text: str, key: Optional[str], started: bool) -> None:
        """TTSWorker playback hook (worker thread). Fires with started=True just
        before the speaker opens and started=False when playback returns, so the
        event timestamps line up with what the user actually heard and the
        VoiceStage.speaking flag is true only while audio is audible."""
        with self._lock:
            self._voice_stage = replace(self._voice_stage, speaking=started)
        if not started:
            return
        self._events.append(
            EventKind.TTS_CUE if kind == "cue" else EventKind.TTS_SPEAK,
            STAGE_VOICE,
            text,
            data={"kind": kind, "key": key},
        )

    def _teardown(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        for obj, method in (
            (self._llm_worker, "stop"),
            (self._tts_worker, "stop"),
            (self._cap, "stop"),
        ):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        try:
            self._metrics.to_csv(self._session.metrics_path)
            self._archive.write_index()
        except Exception:
            pass
        if self._status not in ("finished", "error"):
            self._status = "stopped"
            self._publish_idle()

    def _loop(self) -> None:
        cfg = self.config
        fsm = RoutineFSM(cfg.routine)

        baseline: Optional[BaselinePose] = None
        calib_samples: list = []
        set_analyses: list[HoldAnalysis] = []
        cur: Optional[dict] = None

        last_processed_ts = -1.0
        kps = np.zeros((17, 2), dtype=np.float32)
        scores = np.zeros((17,), dtype=np.float32)
        view = classify_view(kps, scores)
        pose_ready = False
        infer_ms = 0.0
        lift_ms = 0.0
        last_rig = None
        last_lift_ts = 0.0
        last_jpeg_ts = 0.0
        cam_jpeg = None
        overlay_jpeg = None
        frame_times: list[float] = []
        frame_seq = 0

        last_frame_ts = time.monotonic()
        last_live_submit = 0.0
        last_spoken = ""
        view_bad_since: Optional[float] = None
        view_nudge_ts = 0.0
        summary_submit_ts = 0.0
        spoke_summary = False
        pre_summary_text = ""
        summary_text = ""
        t0: Optional[float] = None

        while self._running:
            read = self._cap.read_latest_with_ts(timeout=2.0)
            now = time.monotonic()
            if read is None:
                self._events.append(
                    EventKind.CAMERA_LOST, STAGE_CAMERA, "no frame for 2s"
                )
                self._status = "error"
                self._error = "camera stopped delivering frames"
                self._publish_idle()
                return
            frame, frame_ts = read

            if frame_ts != last_processed_ts:
                last_processed_ts = frame_ts
                frame_seq += 1
                t_infer = time.perf_counter()
                kps, scores = self._pose.infer(frame)
                infer_ms = (time.perf_counter() - t_infer) * 1000.0
                view = classify_view(kps, scores)
                pose_ready = self._pose_ready(scores, view)
                if self._buf3d is not None:
                    self._buf3d.push(self._coco_to_h36m(kps, scores))
                frame_times.append(now)  # one entry per NEW camera frame -> fps
                frame_times = [t for t in frame_times if now - t < 1.0]

            if (
                self._buf3d is not None
                and self._buf3d.ready()
                and (now - last_lift_ts) >= _LIFT_INTERVAL_S
            ):
                t_lift = time.perf_counter()
                try:
                    last_rig = self._buf3d.lift(frame.shape[0], frame.shape[1])
                except Exception as exc:  # pragma: no cover - MPS dependent
                    self._events.append(EventKind.ERROR, STAGE_POSE, f"3D lift: {exc}")
                lift_ms = (time.perf_counter() - t_lift) * 1000.0
                last_lift_ts = now

            if now - last_jpeg_ts >= _JPEG_INTERVAL_S:
                cam_jpeg = to_jpeg(
                    mirror(frame), cfg.jpeg_max_width, cfg.jpeg_quality
                )
                overlay_jpeg = to_jpeg(
                    draw_pose_overlay(frame, kps, scores),
                    cfg.jpeg_max_width,
                    cfg.jpeg_quality,
                )
                last_jpeg_ts = now

            side = fsm.current_side
            view_ok = view in self._exercises["left"].target.valid_views
            in_target = False
            violations: list[RuleViolation] = []
            measured_deg = float("nan")
            if fsm.phase is RoutinePhase.HOLD and side is not None and view_ok:
                ex = self._exercises[side]
                pf = PoseFrame(now, kps, scores, frame.shape[:2])
                measured = ex.measure(pf, baseline=baseline)
                measured_deg = float(measured.get("head_lateral_tilt", float("nan")))
                in_target, violations = score_frame(ex.target, measured)

            if fsm.phase is RoutinePhase.POSITIONING and pose_ready:
                calib_samples.append((kps, scores))

            if self._start_requested:
                self._start_requested = False
                fsm.start(now)
                self._status = "running"
                self._events.set_origin(now)
                self._events.append(
                    EventKind.SESSION_START, STAGE_ROUTINE, "routine started"
                )

            for ev in fsm.update(now, pose_ready, in_target):
                if ev.kind == EV_POSITION_OK:
                    t0 = now
                    self._events.append(
                        EventKind.POSITION_OK, STAGE_ROUTINE, "ตำแหน่งพร้อม"
                    )
                    try:
                        baseline = calibrate_from_samples(
                            calib_samples, min_clean_frames=30
                        )
                        self._events.append(
                            EventKind.CALIBRATED,
                            STAGE_SCORING,
                            f"neutral tilt {baseline.head_lateral_tilt_deg:+.1f}deg",
                            data={"samples": baseline.sample_count},
                        )
                    except CalibrationError as exc:
                        baseline = BaselinePose(0.0, 0.0, 0.0, 0, now)
                        self._events.append(
                            EventKind.CALIBRATION_FAILED, STAGE_SCORING, str(exc)
                        )
                elif ev.kind == EV_COUNTDOWN:
                    self._tts_worker.play_cue(f"count_{ev.value}")
                    self._events.append(
                        EventKind.COUNTDOWN, STAGE_ROUTINE, str(ev.value)
                    )
                elif ev.kind == EV_SET_STARTED:
                    self._tts_worker.play_cue(f"start_{ev.value}")
                    self._events.append(
                        EventKind.SET_STARTED,
                        STAGE_ROUTINE,
                        f"set {fsm.set_index + 1} · {ev.value}",
                        data={"side": ev.value, "set_index": fsm.set_index},
                    )
                    last_frame_ts = now
                    cur = {
                        "in_target_ms": 0,
                        "drift_count": 0,
                        "max_sev": {
                            j.name: 0.0
                            for j in self._exercises[ev.value].target.joints
                        },
                        "was_in_target": False,
                    }
                    last_live_submit = 0.0
                    last_spoken = self._llm_worker.latest() or ""
                elif ev.kind == EV_SET_COMPLETE and cur is not None:
                    done_side = fsm.config.order[ev.value]
                    ex = self._exercises[done_side]
                    analysis = score_hold(
                        ex.name,
                        {
                            "in_target_ms": cur["in_target_ms"],
                            "drift_count": cur["drift_count"],
                            "completed_ts": now,
                        },
                        ex.target,
                        cur["max_sev"],
                    )
                    set_analyses.append(analysis)
                    self._events.append(
                        EventKind.SET_COMPLETE,
                        STAGE_SCORING,
                        f"เซ็ตที่ {ev.value + 1} ได้ {analysis.score}/100",
                        data={
                            "set_index": ev.value,
                            "score": analysis.score,
                            "in_target_ms": analysis.in_target_ms,
                            "drift_count": analysis.drift_count,
                        },
                    )
                    cur = None
                elif ev.kind == EV_SWITCH_SIDES:
                    self._tts_worker.play_cue(f"switch_{ev.value}")
                    self._events.append(
                        EventKind.SWITCH_SIDES,
                        STAGE_ROUTINE,
                        CUE_PHRASES[f"switch_{ev.value}"],
                        data={"next_side": ev.value},
                    )
                elif ev.kind == EV_ROUTINE_COMPLETE:
                    self._tts_worker.play_cue("done")
                    self._events.append(
                        EventKind.ROUTINE_COMPLETE, STAGE_ROUTINE, CUE_PHRASES["done"]
                    )
                    agg = _aggregate(set_analyses, self._exercises["left"].name)
                    self._submit_llm(agg, self._exercises["left"], "summary")
                    summary_submit_ts = now
                    spoke_summary = False
                    pre_summary_text = self._llm_worker.latest() or ""
                    summary_text = ""

            live_score = 0
            live_components: dict = {}
            if fsm.phase is RoutinePhase.HOLD and cur is not None:
                dt = now - last_frame_ts
                if in_target:
                    cur["in_target_ms"] += int(dt * 1000)
                if cur["was_in_target"] and not in_target:
                    cur["drift_count"] += 1
                    self._events.append(
                        EventKind.DRIFT,
                        STAGE_SCORING,
                        "หลุดจากช่วงเป้าหมาย",
                        data={"set_index": fsm.set_index},
                    )
                cur["was_in_target"] = in_target
                for v in violations:
                    cur["max_sev"][v.name] = max(
                        cur["max_sev"].get(v.name, 0.0), v.severity
                    )

                ex = self._exercises[side] if side else self._exercises["left"]
                partial = score_hold(
                    ex.name,
                    {
                        "in_target_ms": cur["in_target_ms"],
                        "drift_count": cur["drift_count"],
                        "completed_ts": now,
                    },
                    ex.target,
                    cur["max_sev"],
                )
                live_score, live_components = partial.score, partial.components
                if t0 is not None:
                    self._metrics.append(
                        now - t0,
                        measured_deg,
                        ex.target.joints[0].target_deg,
                        ex.target.joints[0].tolerance_deg,
                        in_target,
                        fsm.set_index,
                        live_score,
                    )

                if (
                    view_ok
                    and side is not None
                    and now - last_live_submit >= cfg.live_submit_interval_s
                ):
                    snap = LiveSnapshot(
                        exercise_name=ex.name,
                        state=HoldState.HOLDING if in_target else HoldState.DRIFTED,
                        progress_ratio=min(
                            1.0, fsm.hold_elapsed_s / fsm.config.hold_s
                        ),
                        current_violations=violations,
                    )
                    self._submit_llm(snap, ex, "live")
                    last_live_submit = now

                txt = self._llm_worker.latest()
                if txt and txt != last_spoken and not txt.startswith("[LLM error"):
                    self._tts_worker.submit_feedback(txt)  # TTS_SPEAK fires in _on_play
                    last_spoken = txt

                if not view_ok:
                    if view_bad_since is None:
                        view_bad_since = now
                        self._events.append(
                            EventKind.VIEW_INVALID, STAGE_POSE, f"view={view.value}"
                        )
                    elif now - view_bad_since > 3.0 and now - view_nudge_ts > 5.0:
                        self._tts_worker.play_cue("face_camera")
                        view_nudge_ts = now
                else:
                    if view_bad_since is not None:
                        self._events.append(EventKind.VIEW_OK, STAGE_POSE, "framing ok")
                    view_bad_since = None

            if (
                fsm.phase is RoutinePhase.SUMMARY
                and not spoke_summary
                and now - summary_submit_ts > 1.0
            ):
                t = self._llm_worker.latest()
                if t and t != pre_summary_text and not t.startswith("[LLM error"):
                    summary_text = t
                    self._tts_worker.submit_feedback(t)  # TTS_SPEAK fires in _on_play
                    spoke_summary = True

            last_frame_ts = now

            self._publish(
                fsm=fsm,
                t0=t0,
                now=now,
                frame=frame,
                frame_seq=frame_seq,
                fps=len(frame_times),
                cam_jpeg=cam_jpeg,
                overlay_jpeg=overlay_jpeg,
                kps=kps,
                scores=scores,
                view=view,
                view_ok=view_ok,
                pose_ready=pose_ready,
                infer_ms=infer_ms,
                lift_ms=lift_ms,
                rig=last_rig,
                in_target=in_target,
                violations=violations,
                measured_deg=measured_deg,
                baseline=baseline,
                cur=cur,
                live_score=live_score,
                live_components=live_components,
                set_analyses=set_analyses,
                summary_text=summary_text,
            )

            if fsm.phase is RoutinePhase.DONE:
                self._finish(set_analyses, summary_text)
                return

            elapsed = time.monotonic() - now
            if elapsed < _FRAME_PERIOD_S:
                time.sleep(_FRAME_PERIOD_S - elapsed)

    @property
    def _buf3d(self):
        if getattr(self, "_buf3d_obj", None) is None:
            if (
                self._buffer_cls is not None
                and self._lifter is not None
                and self._coco_to_h36m is not None
            ):
                self._buf3d_obj = self._buffer_cls(self._lifter)
            else:
                self._buf3d_obj = None
        return self._buf3d_obj

    def _pose_ready(self, scores, view) -> bool:
        return (
            all(float(scores[i]) >= _KP_FLOOR for i in _REQUIRED_KPS)
            and view in self._exercises["left"].target.valid_views
        )

    def _submit_llm(self, payload, exercise, kind: str) -> None:
        prompt = (
            build_hold_summary_prompt(payload, exercise)
            if kind == "summary"
            else build_live_prompt(payload, exercise)
        )
        with self._lock:
            self._llm_stage = replace(
                self._llm_stage,
                submits=self._llm_stage.submits + 1,
                busy=True,
                last_kind=kind,
                last_prompt=prompt,
            )
        self._events.append(
            EventKind.LLM_SUBMIT, STAGE_LLM, kind, data={"prompt": prompt}
        )
        self._llm_worker.submit(payload, exercise=exercise)

    def _finish(self, set_analyses, summary_text: str) -> None:
        scores = [a.score for a in set_analyses]
        overall = round(sum(scores) / len(scores)) if scores else 0
        self._session.write_manifest(
            {
                "session_id": self._session.session_id,
                "exercise_key": self.config.exercise_key,
                "source": self.config.source,
                "tts": self.config.tts,
                "sets": len(scores),
                "set_scores": scores,
                "overall": overall,
                "summary_th": summary_text,
            }
        )
        self._metrics.to_csv(self._session.metrics_path)
        self._archive.write_index()
        self._status = "finished"
        self._publish_idle()

    def _publish_idle(self) -> None:
        """Publish a snapshot outside the frame loop (loading / error / finish)."""
        with self._lock:
            self._snap_seq += 1
            self._snapshot = replace(
                self._snapshot,
                status=self._status,
                loading=tuple(self._load_steps),
                error=self._error,
                llm=self._llm_stage,
                voice=self._voice_stage,
                last_event_seq=self._events.last_seq(),
                seq=self._snap_seq,
            )

    def _publish(self, **kw) -> None:
        fsm = kw["fsm"]
        frame = kw["frame"]
        side = fsm.current_side
        ex = self._exercises[side] if side else self._exercises["left"]
        joint = ex.target.joints[0]
        cur = kw["cur"] or {}
        baseline = kw["baseline"]
        t0 = kw["t0"]
        with self._lock:
            self._snap_seq += 1
            self._snapshot = EngineSnapshot(
                status=self._status,
                loading=tuple(self._load_steps),
                error=self._error,
                elapsed_s=(kw["now"] - t0) if t0 is not None else 0.0,
                camera=CameraStage(
                    source=self.config.source,
                    url=self.config.url,
                    connected=True,
                    frame_w=frame.shape[1],
                    frame_h=frame.shape[0],
                    # NB: counts NEW camera frames in the last 1 s (frame_ts
                    # changed), not loop iterations — the loop spins faster
                    # than the camera and re-reads the same frame.
                    fps=float(kw["fps"]),
                    frame_seq=kw["frame_seq"],
                    jpeg=kw["cam_jpeg"],
                ),
                pose=PoseStage(
                    ok=kw["pose_ready"],
                    keypoints=kw["kps"],
                    scores=kw["scores"],
                    mean_score=float(np.mean(kw["scores"])),
                    view=kw["view"].value,
                    view_ok=kw["view_ok"],
                    infer_ms=kw["infer_ms"],
                    overlay_jpeg=kw["overlay_jpeg"],
                    rig_3d=kw["rig"],
                    rig_conf=h36m_joint_confidences(kw["scores"]),
                    lift_ms=kw["lift_ms"],
                ),
                scoring=ScoringStage(
                    exercise_name=ex.name,
                    exercise_th=ex.display_th,
                    side=side,
                    measured_deg=kw["measured_deg"],
                    target_deg=joint.target_deg,
                    tolerance_deg=joint.tolerance_deg,
                    baseline_tilt_deg=(
                        baseline.head_lateral_tilt_deg if baseline else None
                    ),
                    in_target=kw["in_target"],
                    violations=tuple(kw["violations"]),
                    set_index=fsm.set_index,
                    in_target_ms=int(cur.get("in_target_ms", 0)),
                    drift_count=int(cur.get("drift_count", 0)),
                    live_score=kw["live_score"],
                    live_components=dict(kw["live_components"]),
                    set_scores=tuple(a.score for a in kw["set_analyses"]),
                ),
                llm=self._llm_stage,
                voice=self._voice_stage,
                routine=RoutineStage(
                    phase=fsm.phase.value,
                    set_index=fsm.set_index,
                    sets_total=fsm.config.sets,
                    side=side,
                    next_side=fsm.next_side,
                    position_progress=fsm.position_progress,
                    countdown_value=fsm.countdown_value,
                    hold_elapsed_s=fsm.hold_elapsed_s,
                    hold_remaining_s=fsm.hold_remaining_s,
                    t0=t0,
                    summary_text=kw["summary_text"],
                ),
                last_event_seq=self._events.last_seq(),
                seq=self._snap_seq,
            )


def _aggregate(set_analyses: list[HoldAnalysis], exercise_name: str) -> HoldAnalysis:
    """Mean component scores across sets, worst violation per joint. Moved here
    from src/app.py unchanged."""
    n = max(1, len(set_analyses))
    comp = {
        k: round(sum(a.components.get(k, 0) for a in set_analyses) / n)
        for k in ("duration", "precision", "stability")
    }
    worst: dict[str, RuleViolation] = {}
    for a in set_analyses:
        for v in a.violations:
            if v.name not in worst or v.severity > worst[v.name].severity:
                worst[v.name] = v
    return HoldAnalysis(
        exercise_name=exercise_name,
        score=sum(comp.values()),
        components=comp,
        violations=list(worst.values()),
        in_target_ms=sum(a.in_target_ms for a in set_analyses),
        drift_count=sum(a.drift_count for a in set_analyses),
    )
```

Then replace `src/engine/__init__.py` with this full content (the Task 3
version only exported the event types):

```python
"""Headless pipeline engine. No Streamlit, no OpenCV GUI — this is the object a
future streaming server wraps (see CLAUDE.md "streaming server for mobile
client"). The Streamlit UI in `src/webui/` is a pure consumer of EngineHandle."""

from typing import Protocol

from engine.engine import EngineConfig, EngineDeps, PipelineEngine, default_deps
from engine.events import EventKind, EventLog, PipelineEvent
from engine.state import EngineSnapshot


class EngineHandle(Protocol):
    """What the Streamlit UI is allowed to know about the pipeline."""

    config: EngineConfig

    def start(self) -> None: ...
    def begin_routine(self) -> None: ...
    def stop(self) -> None: ...
    def snapshot(self) -> EngineSnapshot: ...
    def events_since(self, seq: int) -> list: ...
    def metrics(self): ...
    def session(self): ...
    def timeline(self) -> tuple: ...
    def clips(self) -> tuple: ...


__all__ = [
    "EngineConfig",
    "EngineDeps",
    "EngineHandle",
    "EngineSnapshot",
    "EventKind",
    "EventLog",
    "PipelineEngine",
    "PipelineEvent",
    "default_deps",
]
```

- [ ] **Step 8: Run the engine tests**

Run: `uv run pytest tests/engine/test_engine.py -q`
Expected: PASS (10 tests). The full-routine tests take ~3 s each — that is the one
deliberately slow test in the suite.

- [ ] **Step 9: Run everything**

Run: `uv run pytest -q -k "not smoke" && uv run ruff check`
Expected: PASS, clean. `src/app.py` still works — it constructs `TTSWorker(tts)`
positionally and the new parameters default correctly.

- [ ] **Step 10: Smoke-test against real hardware**

Run:
```bash
PYTHONPATH=src uv run python - <<'PY'
import time
from engine.engine import EngineConfig, PipelineEngine
from routine import RoutineConfig

eng = PipelineEngine(EngineConfig(routine=RoutineConfig(hold_s=5.0, order=("left",))))
eng.start()
for _ in range(90):
    s = eng.snapshot()
    print(s.status, [(x.name, x.status) for x in s.loading], s.camera.fps)
    if s.status in ("ready", "error"):
        break
    time.sleep(1)
eng.stop()
PY
```
Expected: every load step reaches `ok` (or `pose3d: failed` if MotionBERT/vendor
is missing — acceptable), `status` becomes `ready`, and camera fps > 0. Quit
before it hangs; this is a manual check, not an automated test.

- [ ] **Step 11: Commit**

```bash
uv run ruff format
git add src/engine src/feedback/tts.py tests
git commit -m "feat(engine): headless PipelineEngine publishing snapshots and events"
```

---

### Task 9: FakeEngine for tests and rehearsal

**Files:**
- Create: `src/engine/fake.py`
- Test: `tests/engine/test_fake.py`

**Interfaces:**
- Consumes: everything from Tasks 3-7 plus `EngineConfig`.
- Produces: `FakeEngine(config=None, clock=time.monotonic, runs_dir=None)` implementing `EngineHandle` with no models, no camera, no audio. It walks the planned timeline against `clock()`, emits the same `EventKind`s a real run does, generates synthetic JPEG frames, and fabricates plausible tilt/score values. Every UI task tests against this. `runs_dir` defaults to a fresh `tempfile.mkdtemp(prefix="fake-session-")` and the session directory is created lazily in `start()`, so `WORKOUT_UI_ENGINE=fake` never writes `runs/fake-session/` into the repo and merely constructing one touches no disk.

**Deliberate simplifications (vs. `PipelineEngine`):**
- No POSITIONING phase and no calibration: `begin_routine()` jumps straight to the first COUNTDOWN (it emits `SESSION_START` + `POSITION_OK` at t0 and never `CALIBRATED` / `CALIBRATION_FAILED`). The humanoid-outline positioning screen is verified on real hardware in Task 15.
- No `LLM_SUBMIT` events and no `AUDIO_SAVED` clips — `LLMStage` counters are fabricated from the snapshot sequence number and `clips()` is always empty.
- `stop()` just flips status to `"finished"`; there is nothing to tear down.

- [ ] **Step 1: Write the failing test**

Create `tests/engine/test_fake.py`:

```python
from pathlib import Path

from engine.engine import EngineConfig
from engine.events import EventKind
from engine.fake import FakeEngine
from routine import RoutineConfig


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _engine(tmp_path):
    clock = _Clock()
    cfg = EngineConfig(
        runs_dir=tmp_path,
        routine=RoutineConfig(hold_s=10.0, order=("left", "right"), countdown_s=3),
    )
    return FakeEngine(config=cfg, clock=clock), clock


def test_starts_idle_then_ready(tmp_path):
    engine, _ = _engine(tmp_path)
    assert engine.snapshot().status == "idle"
    engine.start()
    assert engine.snapshot().status == "ready"
    assert all(s.status == "ok" for s in engine.snapshot().loading)


def test_session_dir_is_created_lazily_under_runs_dir(tmp_path):
    engine, _ = _engine(tmp_path)
    assert list(tmp_path.iterdir()) == []  # constructing touches no disk
    engine.start()
    assert engine.session().root.parent == tmp_path
    assert engine.session().audio_dir.is_dir()


def test_default_runs_dir_is_a_tempdir_not_the_repo():
    engine = FakeEngine(clock=_Clock())
    engine.start()
    root = engine.session().root
    assert "fake-session-" in str(root)
    assert not str(root.resolve()).startswith(str(Path("runs").resolve()))


def test_produces_jpeg_frames(tmp_path):
    engine, _ = _engine(tmp_path)
    engine.start()
    snap = engine.snapshot()
    assert snap.camera.jpeg[:2] == b"\xff\xd8"
    assert snap.pose.overlay_jpeg[:2] == b"\xff\xd8"


def test_walks_the_routine_phases_on_the_injected_clock(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    assert engine.snapshot().routine.phase == "countdown"
    clock.advance(4.0)
    assert engine.snapshot().routine.phase == "hold"
    clock.advance(10.0)
    assert engine.snapshot().routine.phase == "transition"


def test_emits_the_same_event_kinds_as_a_real_run(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    clock.advance(60.0)
    engine.snapshot()
    kinds = {e.kind for e in engine.events_since(0)}
    assert EventKind.SET_STARTED.value in kinds
    assert EventKind.SET_COMPLETE.value in kinds
    assert EventKind.ROUTINE_COMPLETE.value in kinds


def test_reaches_finished_and_reports_set_scores(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    clock.advance(120.0)
    snap = engine.snapshot()
    assert snap.status == "finished"
    assert len(snap.scoring.set_scores) == 2
    assert all(0 <= s <= 100 for s in snap.scoring.set_scores)


def test_metrics_accumulate_during_holds(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    for _ in range(20):
        clock.advance(0.5)
        engine.snapshot()
    assert len(engine.metrics()) > 0


def test_timeline_matches_the_configured_routine(tmp_path):
    engine, _ = _engine(tmp_path)
    assert [e.kind for e in engine.timeline()] == [
        "countdown", "hold", "transition", "countdown", "hold", "summary"
    ]
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `uv run pytest tests/engine/test_fake.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.fake'`.

- [ ] **Step 3: Implement `fake.py`**

Create `src/engine/fake.py`:

```python
"""A models-free EngineHandle.

Two jobs: (1) every UI test drives the dashboard through this instead of loading
6 GB of weights, and (2) `WORKOUT_UI_ENGINE=fake` lets the presenter rehearse the
whole dashboard with no camera and no Apple Silicon.

State advances lazily: `snapshot()` computes everything from `clock()`, so tests
control time by advancing an injected clock instead of sleeping.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from analysis.types import RuleViolation
from engine.encode import to_jpeg
from engine.engine import CUE_PHRASES, EngineConfig
from engine.events import (
    STAGE_LLM,
    STAGE_ROUTINE,
    STAGE_SCORING,
    STAGE_VOICE,
    EventKind,
    EventLog,
)
from engine.overlay import draw_pose_overlay, h36m_joint_confidences
from engine.session import SessionPaths
from engine.state import (
    CameraStage,
    EngineSnapshot,
    LLMStage,
    LoadStep,
    MetricSeries,
    PoseStage,
    RoutineStage,
    ScoringStage,
    VoiceStage,
)
from engine.timeline import plan_timeline

_LOAD_NAMES = ("camera", "pose2d", "pose3d", "llm", "tts")
_FAKE_COACHING = (
    "เอียงศีรษะไปทางซ้ายอีกนิดนะคะ",
    "ดีมาก ค้างไว้แบบนี้ หายใจเข้าออกช้า ๆ",
    "ไหล่ผ่อนคลายลงอีกหน่อยค่ะ",
)


def _synthetic_pose(tilt_deg: float, w: int = 640, h: int = 480):
    """A believable front-view COCO-17 pose with the head tilted by `tilt_deg`."""
    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros((17,), dtype=np.float32)
    cx, sy = w / 2.0, h * 0.55
    half = w * 0.12
    kps[5] = (cx - half, sy)  # l_shoulder
    kps[6] = (cx + half, sy)  # r_shoulder
    neck_len = h * 0.22
    rad = math.radians(tilt_deg)
    kps[0] = (cx + neck_len * math.sin(rad), sy - neck_len * math.cos(rad))  # nose
    kps[3] = (kps[0][0] - w * 0.05, kps[0][1] + h * 0.02)  # l_ear
    kps[4] = (kps[0][0] + w * 0.05, kps[0][1] + h * 0.02)  # r_ear
    kps[11] = (cx - half * 0.8, sy + h * 0.28)  # l_hip
    kps[12] = (cx + half * 0.8, sy + h * 0.28)  # r_hip
    for i in (0, 3, 4, 5, 6, 11, 12):
        scores[i] = 0.92
    return kps, scores


def _synthetic_frame(t: float, w: int = 640, h: int = 480) -> np.ndarray:
    """A dark gradient with a slow horizontal sweep, so the panel visibly moves."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = 30
    frame[:, :, 1] = 34
    frame[:, :, 2] = 40
    x = int((math.sin(t * 0.6) * 0.5 + 0.5) * (w - 40))
    frame[:, x : x + 40] = (60, 66, 78)
    return frame


class FakeEngine:
    """Implements EngineHandle without touching a model, camera, or speaker."""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        clock: Callable[[], float] = time.monotonic,
        runs_dir: Optional[Path | str] = None,
    ):
        self.config = config or EngineConfig()
        self._clock = clock
        # Explicit runs_dir > config.runs_dir if the caller set one > a temp dir.
        # We never default to the repo's ./runs so a `WORKOUT_UI_ENGINE=fake`
        # rehearsal leaves no `runs/fake-session/` behind. Created in start().
        if runs_dir is not None:
            self._runs_dir: Optional[Path] = Path(runs_dir)
        elif config is not None:
            self._runs_dir = Path(self.config.runs_dir)
        else:
            self._runs_dir = None
        self._session: Optional[SessionPaths] = None
        self._events = EventLog(path=None)
        self._metrics = MetricSeries()
        self._timeline = plan_timeline(self.config.routine)
        self._status = "idle"
        self._t0: Optional[float] = None
        self._seq = 0
        self._seen_keys: set[str] = set()
        self._last_metric_t = -1.0

    # -- EngineHandle -----------------------------------------------------

    def start(self) -> None:
        self._ensure_session()
        self._status = "ready"

    def begin_routine(self) -> None:
        self._t0 = self._clock()
        self._status = "running"
        self._events.set_origin(self._t0)
        self._events.append(
            EventKind.SESSION_START, STAGE_ROUTINE, "routine started", ts=self._t0
        )
        self._events.append(
            EventKind.POSITION_OK, STAGE_ROUTINE, "ตำแหน่งพร้อม", ts=self._t0
        )

    def stop(self) -> None:
        self._status = "finished"

    def events_since(self, seq: int):
        return self._events.since(seq)

    def metrics(self) -> MetricSeries:
        return self._metrics

    def session(self) -> SessionPaths:
        return self._ensure_session()

    def _ensure_session(self) -> SessionPaths:
        if self._session is None:
            base = self._runs_dir or Path(tempfile.mkdtemp(prefix="fake-session-"))
            self._session = SessionPaths.create(base, session_id="fake-session")
        return self._session

    def timeline(self):
        return self._timeline

    def clips(self):
        return ()

    def snapshot(self) -> EngineSnapshot:
        now = self._clock()
        self._seq += 1
        phase, side, set_index, prog, remaining, countdown = self._phase_at(now)
        self._emit_events(now, phase, set_index, side)

        tilt, target, tol = self._tilt(now, side)
        in_target = abs(tilt - target) <= tol if side else False
        kps, scores = _synthetic_pose(tilt)
        frame = _synthetic_frame(now)

        elapsed = (now - self._t0) if self._t0 is not None else 0.0
        if phase == "hold" and elapsed - self._last_metric_t >= 0.25:
            self._metrics.append(
                elapsed, tilt, target, tol, in_target, set_index, self._score(set_index)
            )
            self._last_metric_t = elapsed

        set_scores = tuple(
            self._score(i) for i in range(self._sets_completed(now, phase, set_index))
        )
        violations = (
            ()
            if in_target or side is None
            else (RuleViolation("head_lateral_tilt", 0.45, "เอียงศีรษะเพิ่มอีกนิด"),)
        )

        return EngineSnapshot(
            status=self._status,
            loading=tuple(LoadStep(n, "ok", "fake") for n in _LOAD_NAMES),
            error=None,
            elapsed_s=elapsed,
            camera=CameraStage(
                source="fake",
                connected=True,
                frame_w=frame.shape[1],
                frame_h=frame.shape[0],
                fps=30.0,
                frame_seq=self._seq,
                jpeg=to_jpeg(frame, self.config.jpeg_max_width),
            ),
            pose=PoseStage(
                ok=True,
                keypoints=kps,
                scores=scores,
                mean_score=float(np.mean(scores)),
                view="front",
                view_ok=True,
                infer_ms=18.4,
                overlay_jpeg=to_jpeg(
                    draw_pose_overlay(frame, kps, scores), self.config.jpeg_max_width
                ),
                rig_3d=self._rig(now),
                rig_conf=h36m_joint_confidences(scores),
                lift_ms=42.0,
            ),
            scoring=ScoringStage(
                exercise_name=f"neck_stretch_{side or 'left'}",
                exercise_th="ยืดคอด้านซ้าย" if side != "right" else "ยืดคอด้านขวา",
                side=side,
                measured_deg=tilt,
                target_deg=target,
                tolerance_deg=tol,
                baseline_tilt_deg=1.2,
                in_target=in_target,
                violations=violations,
                set_index=set_index,
                in_target_ms=int(prog * self.config.routine.hold_s * 1000 * 0.85),
                drift_count=set_index,
                live_score=self._score(set_index),
                live_components={"duration": 42, "precision": 24, "stability": 18},
                set_scores=set_scores,
            ),
            llm=LLMStage(
                submits=self._seq // 8,
                results=max(0, self._seq // 8 - 1),
                busy=False,
                last_kind="live",
                last_prompt="ผู้ใช้กำลังทำท่า ยืดคอด้านซ้าย (สถานะ: holding …)",
                last_text=_FAKE_COACHING[(self._seq // 8) % len(_FAKE_COACHING)],
                last_latency_ms=1180.0,
            ),
            voice=VoiceStage(engine="fake", speaking=False, clips=()),
            routine=RoutineStage(
                phase=phase,
                set_index=set_index,
                sets_total=self.config.routine.sets,
                side=side,
                next_side=self._next_side(set_index),
                position_progress=1.0,
                countdown_value=countdown,
                hold_elapsed_s=prog * self.config.routine.hold_s,
                hold_remaining_s=remaining,
                t0=self._t0,
                summary_text=(
                    "วันนี้ทำได้ดีมากค่ะ ครั้งหน้าลองเอียงศีรษะให้ค้างนิ่งขึ้นอีกนิด"
                    if phase == "summary"
                    else ""
                ),
            ),
            last_event_seq=self._events.last_seq(),
            seq=self._seq,
        )

    # -- internals --------------------------------------------------------

    def _phase_at(self, now: float):
        cfg = self.config.routine
        if self._t0 is None:
            return "setup", None, 0, 0.0, cfg.hold_s, cfg.countdown_s
        elapsed = now - self._t0
        for entry in self._timeline:
            start, end = entry.offset_s, entry.offset_s + entry.duration_s
            if start <= elapsed < end:
                frac = (elapsed - start) / max(entry.duration_s, 1e-9)
                countdown = max(1, cfg.countdown_s - int(elapsed - start))
                return (
                    entry.kind,
                    entry.side,
                    entry.set_index if entry.set_index is not None else 0,
                    frac,
                    (end - elapsed),
                    countdown,
                )
        self._status = "finished"
        return "done", None, cfg.sets - 1, 1.0, 0.0, 1

    def _emit_events(self, now, phase, set_index, side) -> None:
        """Fire each planned event exactly once, when its segment is entered."""
        if self._t0 is None:
            return
        elapsed = now - self._t0
        for entry in self._timeline:
            if elapsed < entry.offset_s or entry.key in self._seen_keys:
                continue
            self._seen_keys.add(entry.key)
            ts = self._t0 + entry.offset_s
            if entry.kind == "countdown":
                for n in (3, 2, 1):
                    self._events.append(
                        EventKind.COUNTDOWN, STAGE_ROUTINE, str(n), ts=ts
                    )
            elif entry.kind == "hold":
                self._events.append(
                    EventKind.SET_STARTED,
                    STAGE_ROUTINE,
                    f"set {(entry.set_index or 0) + 1} · {entry.side}",
                    data={"side": entry.side, "set_index": entry.set_index},
                    ts=ts,
                )
                self._events.append(
                    EventKind.TTS_CUE,
                    STAGE_VOICE,
                    CUE_PHRASES[f"start_{entry.side}"],
                    ts=ts,
                )
                mid = ts + entry.duration_s / 2.0
                self._events.append(
                    EventKind.TTS_SPEAK, STAGE_VOICE, _FAKE_COACHING[0], ts=mid
                )
            elif entry.kind == "transition":
                idx = entry.set_index or 0
                self._events.append(
                    EventKind.SET_COMPLETE,
                    STAGE_SCORING,
                    f"เซ็ตที่ {idx + 1} ได้ {self._score(idx)}/100",
                    data={"set_index": idx, "score": self._score(idx)},
                    ts=ts,
                )
                self._events.append(
                    EventKind.SWITCH_SIDES,
                    STAGE_ROUTINE,
                    CUE_PHRASES[f"switch_{entry.side}"],
                    ts=ts,
                )
            elif entry.kind == "summary":
                last = self.config.routine.sets - 1
                self._events.append(
                    EventKind.SET_COMPLETE,
                    STAGE_SCORING,
                    f"เซ็ตที่ {last + 1} ได้ {self._score(last)}/100",
                    data={"set_index": last, "score": self._score(last)},
                    ts=ts,
                )
                self._events.append(
                    EventKind.ROUTINE_COMPLETE, STAGE_ROUTINE, CUE_PHRASES["done"], ts=ts
                )
                self._events.append(
                    EventKind.LLM_RESULT,
                    STAGE_LLM,
                    "วันนี้ทำได้ดีมากค่ะ",
                    data={"kind": "summary", "latency_ms": 1400},
                    ts=ts,
                )

    def _tilt(self, now: float, side: Optional[str]):
        target = -35.0 if side != "right" else 35.0
        tol = 10.0
        if self._t0 is None or side is None:
            return 0.0, target, tol
        # Ease into the target, then wobble slightly around it.
        elapsed = now - self._t0
        wobble = math.sin(elapsed * 1.7) * 6.0
        return target + wobble, target, tol

    def _score(self, set_index: int) -> int:
        return [86, 79, 91, 83][set_index % 4]

    def _sets_completed(self, now: float, phase: str, set_index: int) -> int:
        if phase in ("summary", "done"):
            return self.config.routine.sets
        if phase == "transition":
            return set_index + 1
        return set_index

    def _next_side(self, set_index: int) -> Optional[str]:
        order = self.config.routine.order
        nxt = set_index + 1
        return order[nxt] if nxt < len(order) else None

    def _rig(self, now: float) -> np.ndarray:
        """A static-ish H36M-17 rig with a gentle sway, purely for the 3D panel."""
        rig = np.zeros((17, 3), dtype=np.float32)
        heights = [
            0.0, -0.1, -0.5, -0.9, -0.1, -0.5, -0.9,
            0.2, 0.45, 0.6, 0.72, 0.42, 0.2, 0.0, 0.42, 0.2, 0.0,
        ]
        xs = [
            0.0, -0.12, -0.14, -0.15, 0.12, 0.14, 0.15,
            0.0, 0.0, 0.0, 0.0, -0.2, -0.28, -0.3, 0.2, 0.28, 0.3,
        ]
        sway = math.sin(now * 0.8) * 0.04
        for i in range(17):
            rig[i] = (xs[i] + sway * (heights[i] + 1.0), heights[i], 0.0)
        return rig
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/engine/test_fake.py -q`
Expected: PASS (9 tests).

- [ ] **Step 5: Run the whole suite, lint, commit**

```bash
uv run pytest -q -k "not smoke" && uv run ruff check && uv run ruff format
git add src/engine/fake.py tests/engine/test_fake.py
git commit -m "feat(engine): models-free FakeEngine for UI tests and rehearsal"
```

---

## Phase 3 — Streamlit dashboard

### Task 10: UI shell — nav rail, collapse, engine handle, control bar

**Files:**
- Create: `src/webui/__init__.py`, `src/webui/app.py`, `src/webui/nav.py`, `src/webui/runtime.py`, `src/webui/format.py`, `src/webui/components/__init__.py`, `src/webui/components/stage_card.py`, `src/webui/pages/__init__.py`, `src/webui/pages/home.py`, `src/webui/pages/log.py`
- Test: `tests/webui/__init__.py`, `tests/webui/test_format.py`, `tests/webui/test_nav.py`, `tests/webui/test_app_shell.py`

**Interfaces:**
- Consumes: `EngineHandle`, `EngineConfig`, `PipelineEngine`, `FakeEngine`, `EngineSnapshot`.
- Produces:
  - `format.fmt_clock(s) -> str`, `format.fmt_ms(ms) -> str`, `format.fmt_deg(v) -> str`, `format.severity_bar(sev, width=10) -> str`, `format.phase_th(phase) -> str`, `format.status_pill(status) -> tuple[str, str]` (emoji, label), `format.view_label(view, ok) -> str`.
  - `nav.NAV_ITEMS: tuple[tuple[str, str, str], ...]`, `nav.sidebar_css(collapsed: bool) -> str`, `nav.render() -> None`.
  - `runtime.ENGINE_ENV = "WORKOUT_UI_ENGINE"`, `runtime.init_state() -> None`, `runtime.get_engine(kind: str, runs_dir: str) -> EngineHandle` (cached; keyed on the engine kind + runs dir so a fresh process/`clear()` gives a fresh engine), `runtime.render_status() -> None` (a `run_every=0.5` fragment: status pill, elapsed clock, fps, loading progress, error), `runtime.current_engine() -> EngineHandle | None`, `runtime.release_engine() -> None`, `runtime.render_control_bar() -> EngineHandle | None`.
  - `stage_card.stage_card(title: str, status: str = "idle", badge: str = "") -> DeltaGenerator` — a context manager yielding the card body container.
  - `pages.home.render(engine)` / `pages.log.render(engine)` — stubs in this task, filled by Tasks 11-14.

- [ ] **Step 1: Write the failing formatter tests**

Create `tests/webui/__init__.py` (empty) and `tests/webui/test_format.py`:

```python
from webui.format import (
    fmt_clock,
    fmt_deg,
    fmt_ms,
    phase_th,
    severity_bar,
    status_pill,
    view_label,
)


def test_fmt_clock_is_mm_ss():
    assert fmt_clock(0) == "00:00"
    assert fmt_clock(67.4) == "01:07"
    assert fmt_clock(3599) == "59:59"


def test_fmt_clock_clamps_negatives_to_zero():
    assert fmt_clock(-5) == "00:00"


def test_fmt_ms_has_one_decimal():
    assert fmt_ms(18.42) == "18.4 ms"


def test_fmt_deg_shows_sign_and_handles_nan():
    assert fmt_deg(-34.21) == "-34.2°"
    assert fmt_deg(12.0) == "+12.0°"
    assert fmt_deg(float("nan")) == "—"


def test_severity_bar_scales_with_severity():
    assert severity_bar(0.0, width=10).count("█") == 0
    assert severity_bar(0.5, width=10).count("█") == 5
    assert severity_bar(1.5, width=10).count("█") == 10
    assert len(severity_bar(0.3, width=10)) == 10


def test_phase_th_translates_known_phases_and_passes_through_unknown():
    assert phase_th("hold") == "ยืดค้าง"
    assert phase_th("countdown") == "นับถอยหลัง"
    assert phase_th("weird") == "weird"


def test_status_pill_returns_emoji_and_label():
    emoji, label = status_pill("running")
    assert emoji and label == "Running"
    assert status_pill("error")[1] == "Error"


def test_view_label_marks_bad_framing():
    assert "front" in view_label("front", True)
    assert view_label("side", False).startswith("⚠")
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run pytest tests/webui/test_format.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'webui'`.

Streamlit requirement for this phase: `streamlit>=1.49,<2` (add with
already declared in Task 1). 1.49 is the floor because every
`use_container_width=True` below is written as `width="stretch"` — supported on
`st.button` / `st.download_button` since 1.48 and on `st.plotly_chart`,
`st.dataframe`, `st.image` since 1.49; `use_container_width` is deprecated on
all of them. The collapse CSS targets the 1.49+ `stSidebarCollapsedControl`
test id.

- [ ] **Step 3: Implement `format.py`**

Create `src/webui/__init__.py` (empty) and `src/webui/format.py`:

```python
"""Pure display formatters. No Streamlit import — so they stay unit-testable."""

from __future__ import annotations

import math

_PHASE_TH = {
    "setup": "เริ่มต้น",
    "positioning": "จัดท่า",
    "countdown": "นับถอยหลัง",
    "hold": "ยืดค้าง",
    "transition": "เปลี่ยนข้าง",
    "summary": "สรุปผล",
    "done": "จบ",
}

_STATUS_PILL = {
    "idle": ("⚪", "Idle"),
    "loading": ("🟡", "Loading"),
    "ready": ("🔵", "Ready"),
    "running": ("🟢", "Running"),
    "finished": ("✅", "Finished"),
    "error": ("🔴", "Error"),
    "ok": ("🟢", "OK"),
    "warn": ("🟠", "Warn"),
    "active": ("🟢", "Active"),
    "failed": ("🔴", "Failed"),
    "skipped": ("⚪", "Skipped"),
    "pending": ("⚪", "Pending"),
}


def fmt_clock(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_ms(ms: float) -> str:
    return f"{ms:.1f} ms"


def fmt_deg(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.1f}°"


def severity_bar(severity: float, width: int = 10) -> str:
    filled = int(round(max(0.0, min(1.0, severity)) * width))
    return "█" * filled + "░" * (width - filled)


def phase_th(phase: str) -> str:
    return _PHASE_TH.get(phase, phase)


def status_pill(status: str) -> tuple[str, str]:
    return _STATUS_PILL.get(status, ("⚪", status.title()))


def view_label(view: str, ok: bool) -> str:
    return f"👁 {view}" if ok else f"⚠ {view} (rotate to face the camera)"
```

- [ ] **Step 4: Run the formatter tests**

Run: `uv run pytest tests/webui/test_format.py -q`
Expected: PASS (8 tests).

- [ ] **Step 5: Write the failing nav + shell tests**

Create `tests/webui/test_nav.py`:

```python
from webui.nav import NAV_ITEMS, sidebar_css


def test_nav_has_exactly_home_and_log():
    assert [key for key, _, _ in NAV_ITEMS] == ["home", "log"]
    assert [label for _, label, _ in NAV_ITEMS] == ["Home", "Log"]


def test_collapsed_css_hides_the_sidebar():
    css = sidebar_css(True)
    assert '[data-testid="stSidebar"]' in css
    assert "display: none" in css
    assert css.startswith("<style>") and css.endswith("</style>")


def test_expanded_css_is_inert():
    assert "display: none" not in sidebar_css(False)
```

Create `tests/webui/test_app_shell.py`:

```python
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "src" / "webui" / "app.py")


@pytest.fixture(autouse=True)
def fake_engine_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKOUT_UI_ENGINE", "fake")
    monkeypatch.setenv("WORKOUT_RUNS_DIR", str(tmp_path))
    # `get_engine` is an `st.cache_resource` singleton that outlives AppTest
    # instances; clear it so every test gets a fresh FakeEngine.
    from webui.runtime import get_engine

    get_engine.clear()
    yield
    get_engine.clear()


def _run():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def test_app_renders_without_exceptions():
    at = _run()
    assert not at.exception


def test_default_page_is_home():
    at = _run()
    assert at.session_state["page"] == "home"


def test_sidebar_exposes_home_and_log_buttons():
    at = _run()
    labels = [b.label for b in at.sidebar.button]
    assert any("Home" in label for label in labels)
    assert any("Log" in label for label in labels)


def test_clicking_log_switches_the_page():
    at = _run()
    log_button = next(b for b in at.sidebar.button if "Log" in b.label)
    log_button.click().run()
    assert at.session_state["page"] == "log"


def test_minimize_button_collapses_the_nav():
    at = _run()
    assert at.session_state["nav_collapsed"] is False
    collapse = next(b for b in at.sidebar.button if b.key == "nav_collapse")
    collapse.click().run()
    assert at.session_state["nav_collapsed"] is True


def test_collapsed_nav_offers_a_restore_button():
    at = _run()
    next(b for b in at.sidebar.button if b.key == "nav_collapse").click().run()
    assert any(b.key == "nav_expand" for b in at.button)


def test_control_bar_start_button_begins_the_routine():
    at = _run()
    start = next(b for b in at.button if b.key == "ctl_start")
    start.click().run()
    engine = at.session_state["engine"]
    assert engine.snapshot().routine.t0 is not None


def test_start_is_disabled_and_inert_once_the_routine_is_running():
    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    engine = at.session_state["engine"]
    start = next(b for b in at.button if b.key == "ctl_start")
    assert start.proto.disabled is True
    # AppTest does not enforce `disabled`, so a second click exercises the guard.
    start.click().run()
    starts = [e for e in engine.events_since(0) if e.kind == "session_start"]
    assert len(starts) == 1
```

- [ ] **Step 6: Run and confirm failure**

Run: `uv run pytest tests/webui -q`
Expected: FAIL — `webui.nav` missing / `AppTest.from_file` cannot find the app.

- [ ] **Step 7: Implement `nav.py`**

Create `src/webui/nav.py`:

```python
"""Left navigation rail: Home / Log, with a minimize button.

Collapse is done by hiding Streamlit's own sidebar with CSS and swapping in a
restore button in the main area. Streamlit's built-in chevron keeps working
either way, so if the `data-testid` selector ever drifts the app degrades to
"the collapse button does nothing visible", never to a broken page.
"""

from __future__ import annotations

import streamlit as st

NAV_ITEMS = (
    ("home", "Home", "🏠"),
    ("log", "Log", "🗒️"),
)

_COLLAPSED_CSS = """<style>
[data-testid="stSidebar"] { display: none; }
[data-testid="stSidebarCollapsedControl"] { display: none; }
</style>"""


def sidebar_css(collapsed: bool) -> str:
    return _COLLAPSED_CSS if collapsed else "<style></style>"


def render() -> None:
    """Draw the rail (or the restore button when collapsed)."""
    st.markdown(sidebar_css(st.session_state["nav_collapsed"]), unsafe_allow_html=True)

    if st.session_state["nav_collapsed"]:
        if st.button("☰", key="nav_expand", help="Show navigation"):
            st.session_state["nav_collapsed"] = False
            st.rerun()
        return

    with st.sidebar:
        st.markdown("### Workout AI")
        st.caption("Office-syndrome stretch coach")
        for key, label, icon in NAV_ITEMS:
            active = st.session_state["page"] == key
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{key}",
                width="stretch",
                type="primary" if active else "secondary",
            ):
                st.session_state["page"] = key
                st.rerun()
        st.divider()
        if st.button(
            "◀  Minimize", key="nav_collapse", width="stretch"
        ):
            st.session_state["nav_collapsed"] = True
            st.rerun()
```

- [ ] **Step 8: Implement `runtime.py`**

Create `src/webui/runtime.py`:

```python
"""Engine ownership + the session control bar.

The engine is a `st.cache_resource` singleton keyed on the config that produced
it, so Streamlit's reruns never reload 6 GB of weights. Set
`WORKOUT_UI_ENGINE=fake` to swap in FakeEngine (UI tests, rehearsal).
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from engine.engine import EngineConfig, PipelineEngine
from webui.format import fmt_clock, status_pill

ENGINE_ENV = "WORKOUT_UI_ENGINE"
RUNS_DIR_ENV = "WORKOUT_RUNS_DIR"

# Only neck stretch is implemented. The other five are listed (greyed out, as a
# "coming soon" caption under the picker) so the roadmap is visible during the
# demo. Thai names come from the exercise registry's `display_th`; the picker
# itself only offers the enabled entries.
EXERCISE_CHOICES = (
    ("neck_stretch", "ยืดคอ (Neck stretch)", True),
    ("neck_flexion_stretch", "ก้มคอไปด้านหน้า (Neck flexion)", False),
    ("shoulder_stretch", "ยืดไหล่ (Shoulder)", False),
    ("chest_shoulder_stretch", "ยืดอกและไหล่ (Chest / shoulder)", False),
    ("front_hand_stretch", "ยืดข้อมือด้านหน้า (Front hand)", False),
    ("back_hand_stretch", "ยืดข้อมือด้านหลัง (Back hand)", False),
)


def _runs_dir() -> Path:
    return Path(os.getenv(RUNS_DIR_ENV, "runs"))


def _config_from_state() -> EngineConfig:
    return EngineConfig(
        source=st.session_state["source"],
        url=st.session_state["ip_url"] or None,
        tts=st.session_state["tts"],
        exercise_key=st.session_state["exercise_key"],
        enable_3d=st.session_state["enable_3d"],
        runs_dir=_runs_dir(),
    )


@st.cache_resource(show_spinner=False)
def get_engine(kind: str, runs_dir: str):
    """One engine per (kind, runs dir). The cache key is deliberately *not* the
    full config: the engine is a process-wide singleton holding 6 GB of weights,
    and `release_engine()` clears it before a new config can be built. The
    config itself is read from session_state at build time. Started eagerly so
    model loading overlaps with the user reading the page."""
    cfg = _config_from_state()
    if kind == "fake":
        from engine.fake import FakeEngine

        engine = FakeEngine(config=cfg, runs_dir=Path(runs_dir))
    else:
        engine = PipelineEngine(cfg)
    engine.start()
    return engine


def init_state() -> None:
    st.session_state.setdefault("page", "home")
    st.session_state.setdefault("nav_collapsed", False)
    st.session_state.setdefault("source", "webcam")
    st.session_state.setdefault("ip_url", "")
    st.session_state.setdefault("tts", "voxcpm")
    st.session_state.setdefault("exercise_key", "neck_stretch")
    st.session_state.setdefault("enable_3d", True)
    st.session_state.setdefault("engine", None)
    st.session_state.setdefault("last_status", "idle")
    st.session_state.setdefault("log_seq", 0)
    st.session_state.setdefault("log_events", [])


def current_engine():
    return st.session_state.get("engine")


def release_engine() -> None:
    engine = current_engine()
    if engine is not None:
        engine.stop()
    st.session_state["engine"] = None
    get_engine.clear()


def render_control_bar():
    """Draw the top bar and return the live engine (None until it is built)."""
    cols = st.columns([1.1, 1.6, 1.6, 1.0, 1.0, 2.2])

    with cols[0]:
        st.selectbox(
            "Camera",
            options=["webcam", "ip"],
            key="source",
            help="webcam = this laptop; ip = phone running the IP Webcam app",
        )
    with cols[1]:
        st.text_input(
            "IP Webcam URL",
            key="ip_url",
            placeholder="http://192.168.1.42:8080/video",
            disabled=st.session_state["source"] != "ip",
        )
    with cols[2]:
        labels = {k: label for k, label, _ in EXERCISE_CHOICES}
        st.selectbox(
            "Exercise",
            options=[k for k, _, enabled in EXERCISE_CHOICES if enabled],
            format_func=lambda k: labels[k],
            key="exercise_key",
        )
        disabled = [label for _, label, enabled in EXERCISE_CHOICES if not enabled]
        st.caption("Coming soon: " + ", ".join(d.split(" (")[0] for d in disabled))
    with cols[3]:
        st.selectbox("Voice", options=["voxcpm", "gemini"], key="tts")

    engine = current_engine()
    snap = engine.snapshot() if engine is not None else None
    # Start is a two-phase button: with no engine it builds one (model load);
    # with a ready engine it begins the routine. It is disabled while loading,
    # running or finished so `begin_routine()` can never fire twice.
    start_disabled = snap is not None and snap.status != "ready"

    with cols[4]:
        st.write("")
        if st.button(
            "▶ Start",
            key="ctl_start",
            type="primary",
            width="stretch",
            disabled=start_disabled,
        ):
            if st.session_state["source"] == "ip" and not st.session_state["ip_url"]:
                st.error("An IP Webcam URL is required for the ip source.")
            else:
                if engine is None:
                    engine = get_engine(
                        os.getenv(ENGINE_ENV, "pipeline").lower(), str(_runs_dir())
                    )
                    st.session_state["engine"] = engine
                snap = engine.snapshot()
                if snap.status == "ready" and snap.routine.t0 is None:
                    engine.begin_routine()
                elif snap.status == "loading":
                    st.info("Loading models — Start re-enables when Ready.")
        st.write("")
        if st.button("■ Stop", key="ctl_stop", width="stretch"):
            release_engine()
            engine = None

    with cols[5]:
        render_status()

    return engine


@st.fragment(run_every=0.5)
def render_status() -> None:
    """Status pill, elapsed clock, fps, loading progress and error — polled
    every 0.5 s so the ~40 s model load is visible without user interaction.
    Everything is drawn inside this fragment (fragments must not write to
    containers outside themselves)."""
    engine = current_engine()
    snap = engine.snapshot() if engine is not None else None
    status = snap.status if snap else "idle"
    emoji, label = status_pill(status)
    elapsed = fmt_clock(snap.elapsed_s if snap else 0.0)
    fps = snap.camera.fps if snap else 0.0
    st.markdown(f"### {emoji} {label}")
    st.caption(
        f"elapsed {elapsed} · {fps:.0f} fps · session "
        f"{engine.session().session_id if engine else '—'}"
    )

    if snap is not None and snap.status == "loading":
        with st.status("Loading models…", expanded=True):
            for step in snap.loading:
                icon, _ = status_pill(step.status)
                st.write(f"{icon} **{step.name}** — {step.status} {step.detail}")

    if snap is not None and snap.error:
        st.error(snap.error)

    # The Start button's `disabled` flag lives outside this fragment; rerun the
    # whole page once when loading finishes so it re-enables.
    if status != st.session_state["last_status"]:
        st.session_state["last_status"] = status
        if status in ("ready", "error"):
            st.rerun()
```

- [ ] **Step 9: Implement `stage_card.py` and the page stubs**

Create `src/webui/components/__init__.py` (empty) and
`src/webui/components/stage_card.py`:

```python
"""Shared chrome for every pipeline-stage panel, so the six components read as
one system: title, status pill, and a latency/throughput badge."""

from __future__ import annotations

from contextlib import contextmanager

import streamlit as st

from webui.format import status_pill


@contextmanager
def stage_card(title: str, status: str = "idle", badge: str = ""):
    with st.container(border=True):
        head = st.columns([4, 2])
        emoji, label = status_pill(status)
        head[0].markdown(f"**{title}**")
        head[1].markdown(
            f"<div style='text-align:right'>{emoji} {label}"
            f"{' · <code>' + badge + '</code>' if badge else ''}</div>",
            unsafe_allow_html=True,
        )
        body = st.container()
        with body:
            yield body
```

Create `src/webui/pages/__init__.py` (empty), `src/webui/pages/home.py`:

```python
"""Home — all six pipeline stages on one page. Filled in by Tasks 11-13."""

from __future__ import annotations

import streamlit as st


def render(engine) -> None:
    if engine is None:
        st.info("Press **▶ Start** to load the models and begin the routine.")
        return
    st.caption("Pipeline panels are added in Tasks 11-13.")
```

and `src/webui/pages/log.py`:

```python
"""Log — the detailed event stream, metric history and audio archive.
Filled in by Task 14."""

from __future__ import annotations

import streamlit as st


def render(engine) -> None:
    st.caption("Log page is built in Task 14.")
```

- [ ] **Step 10: Implement `app.py`**

Create `src/webui/app.py`:

```python
"""Streamlit entry point.

Run with:  uv run streamlit run src/webui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The Streamlit script is executed by path, not as a package, so `src/` is not on
# sys.path yet. Mirrors tests/conftest.py.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st  # noqa: E402

from webui import nav, runtime  # noqa: E402
from webui.pages import home, log  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="Workout AI — Stretch Coach Demo",
        page_icon="🧘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    runtime.init_state()
    nav.render()
    engine = runtime.render_control_bar()
    st.divider()
    if st.session_state["page"] == "log":
        log.render(engine)
    else:
        home.render(engine)


main()
```

- [ ] **Step 11: Run the UI tests**

Run: `uv run pytest tests/webui -q`
Expected: PASS (12 tests). If `AppTest` reports a timeout, raise
`default_timeout`; the FakeEngine path does no I/O so 30 s is generous.

- [ ] **Step 12: Launch it and look at it**

Run: `WORKOUT_UI_ENGINE=fake uv run streamlit run src/webui/app.py`
Open the printed localhost URL and verify by eye:
1. The sidebar shows **Home** and **Log**; clicking Log switches pages.
2. **◀ Minimize** hides the sidebar and a **☰** button appears top-left; clicking it restores the sidebar.
3. The control bar's IP URL field is disabled while the source is `webcam`.
4. **▶ Start** flips the status pill to Running and the elapsed clock / fps tick on their own every 0.5 s with no interaction (the status block is a `run_every=0.5` fragment; with the real engine the same block shows the per-model loading progress during the ~40 s load, and Start stays disabled until Ready).

If step 2's CSS does not hide the sidebar, note the installed Streamlit version
and inspect the sidebar element's `data-testid` in the browser devtools; update
`_COLLAPSED_CSS` in `nav.py` and re-verify. Do not proceed with a broken collapse.

- [ ] **Step 13: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/webui tests/webui
git commit -m "feat(webui): Streamlit shell with collapsible nav and engine control bar"
```

---

### Task 11: Home — camera, pose, and 3-D rig panels

**Files:**
- Create: `src/webui/components/video.py`, `src/webui/components/rig3d.py`
- Modify: `src/webui/pages/home.py`
- Test: `tests/webui/test_video_panel.py`, `tests/webui/test_rig3d.py`

**Interfaces:**
- Consumes: `EngineSnapshot.camera`, `EngineSnapshot.pose`, `overlay.H36M_BONES`, `stage_card`.
- Produces:
  - `video.camera_panel(snapshot) -> None`, `video.pose_panel(snapshot) -> None`.
  - `video.camera_caption(cam) -> str` and `video.pose_caption(pose) -> str` — pure, tested.
  - `rig3d.rig_figure(rig, conf, threshold=0.3) -> plotly.graph_objects.Figure` — pure, tested. Returns an empty-annotated figure when `rig is None`.
  - `rig3d.rig_panel(snapshot) -> None`.

- [ ] **Step 1: Write the failing tests**

Create `tests/webui/test_video_panel.py`:

```python
from engine.state import CameraStage, PoseStage
from webui.components.video import camera_caption, pose_caption


def test_camera_caption_reports_source_resolution_and_fps():
    cap = camera_caption(
        CameraStage(source="webcam", connected=True, frame_w=1280, frame_h=720, fps=28.6)
    )
    assert "webcam" in cap
    assert "1280×720" in cap
    assert "29 fps" in cap or "28 fps" in cap


def test_camera_caption_shows_the_ip_host_when_streaming():
    cap = camera_caption(
        CameraStage(source="ip", url="http://192.168.1.42:8080/video", connected=True)
    )
    assert "192.168.1.42" in cap


def test_camera_caption_flags_a_disconnected_source():
    assert "disconnected" in camera_caption(CameraStage(connected=False)).lower()


def test_pose_caption_reports_confidence_view_and_latency():
    cap = pose_caption(
        PoseStage(ok=True, mean_score=0.81, view="front", view_ok=True, infer_ms=18.4)
    )
    assert "0.81" in cap
    assert "front" in cap
    assert "18.4 ms" in cap


def test_pose_caption_warns_on_invalid_framing():
    assert "⚠" in pose_caption(PoseStage(view="side", view_ok=False))
```

Create `tests/webui/test_rig3d.py`:

```python
import numpy as np

from engine.overlay import H36M_BONES
from webui.components.rig3d import rig_figure


def _rig():
    rng = np.random.default_rng(0)
    return rng.normal(size=(17, 3)).astype(np.float32)


def test_none_rig_returns_a_figure_with_a_placeholder_annotation():
    fig = rig_figure(None, None)
    assert fig.layout.annotations
    assert "3D" in fig.layout.annotations[0].text


def test_full_confidence_draws_every_bone_plus_the_joint_cloud():
    conf = np.ones(17, dtype=np.float32)
    fig = rig_figure(_rig(), conf)
    assert len(fig.data) == len(H36M_BONES) + 1


def test_low_confidence_bones_are_dropped():
    conf = np.ones(17, dtype=np.float32)
    conf[3] = 0.05  # right ankle
    fig = rig_figure(_rig(), conf)
    dropped = sum(1 for a, b in H36M_BONES if 3 in (a, b))
    assert len(fig.data) == len(H36M_BONES) + 1 - dropped


def test_figure_hides_axes_for_a_clean_demo_look():
    fig = rig_figure(_rig(), np.ones(17, dtype=np.float32))
    assert fig.layout.scene.xaxis.visible is False
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run pytest tests/webui/test_video_panel.py tests/webui/test_rig3d.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'webui.components.video'`.

- [ ] **Step 3: Implement `video.py`**

Create `src/webui/components/video.py`:

```python
"""Components 1 and 2: the camera feed and the pose model's output."""

from __future__ import annotations

from urllib.parse import urlparse

import streamlit as st

from engine.state import CameraStage, PoseStage
from webui.components.stage_card import stage_card
from webui.format import fmt_ms, view_label

_PLACEHOLDER = "Waiting for the first frame…"


def camera_caption(cam: CameraStage) -> str:
    if not cam.connected:
        return "disconnected — check the camera or the IP Webcam URL"
    where = cam.source
    if cam.source == "ip" and cam.url:
        where = f"ip · {urlparse(cam.url).hostname}"
    return f"{where} · {cam.frame_w}×{cam.frame_h} · {cam.fps:.0f} fps"


def pose_caption(pose: PoseStage) -> str:
    return (
        f"mean confidence {pose.mean_score:.2f} · "
        f"{view_label(pose.view, pose.view_ok)} · {fmt_ms(pose.infer_ms)}"
    )


def camera_panel(snapshot) -> None:
    cam = snapshot.camera
    with stage_card(
        "1 · Camera input",
        "ok" if cam.connected else "warn",
        f"{cam.fps:.0f} fps",
    ):
        if cam.jpeg:
            st.image(cam.jpeg, width="stretch")
        else:
            st.info(_PLACEHOLDER)
        st.caption(camera_caption(cam))


def pose_panel(snapshot) -> None:
    pose = snapshot.pose
    status = "ok" if (pose.ok and pose.view_ok) else "warn"
    with stage_card("2 · Pose estimation → COCO-17", status, fmt_ms(pose.infer_ms)):
        if pose.overlay_jpeg:
            st.image(pose.overlay_jpeg, width="stretch")
        else:
            st.info(_PLACEHOLDER)
        st.caption(pose_caption(pose))
        if pose.scores is not None:
            # The five joints the view gate + head_lateral_tilt_2d depend on.
            names = ("nose", "L-ear", "R-ear", "L-sh", "R-sh")
            idx = (0, 3, 4, 5, 6)
            cols = st.columns(len(idx))
            for col, name, i in zip(cols, names, idx):
                col.metric(name, f"{float(pose.scores[i]):.2f}")
```

- [ ] **Step 4: Implement `rig3d.py`**

Create `src/webui/components/rig3d.py`:

```python
"""The 3-D rig panel — MotionBERT-Lite output, VISUALIZATION ONLY.

Measurements come from 2D keypoints (see CLAUDE.md "2D-direct measurement");
this panel exists to show the lift, not to justify a score. The caption says so
explicitly so the demo audience is never misled.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from engine.overlay import H36M_BONES
from webui.components.stage_card import stage_card
from webui.format import fmt_ms

_BONE_COLOR = "#4cc9f0"
_JOINT_COLOR = "#90ee90"


def rig_figure(rig, conf, threshold: float = 0.3) -> go.Figure:
    fig = go.Figure()
    if rig is None:
        fig.add_annotation(
            text="3D rig warming up (needs 27 frames)…",
            showarrow=False,
            font=dict(size=13),
        )
    else:
        rig = np.asarray(rig, dtype=np.float32)
        conf = (
            np.ones(rig.shape[0], dtype=np.float32) if conf is None
            else np.asarray(conf, dtype=np.float32)
        )
        for a, b in H36M_BONES:
            if conf[a] < threshold or conf[b] < threshold:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=[float(rig[a, 0]), float(rig[b, 0])],
                    y=[float(rig[a, 2]), float(rig[b, 2])],
                    z=[float(-rig[a, 1]), float(-rig[b, 1])],
                    mode="lines",
                    line=dict(color=_BONE_COLOR, width=6),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        visible = conf >= threshold
        fig.add_trace(
            go.Scatter3d(
                x=rig[visible, 0].tolist(),
                y=rig[visible, 2].tolist(),
                z=(-rig[visible, 1]).tolist(),
                mode="markers",
                marker=dict(size=4, color=_JOINT_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
        ),
    )
    return fig


def rig_panel(snapshot) -> None:
    pose = snapshot.pose
    with stage_card(
        "2b · 3D rig (visualization only)",
        "ok" if pose.rig_3d is not None else "pending",
        fmt_ms(pose.lift_ms),
    ):
        st.plotly_chart(
            rig_figure(pose.rig_3d, pose.rig_conf),
            width="stretch",
            key="rig3d",  # constant: a changing key remounts and resets drag-rotation
        )
        st.caption(
            "MotionBERT-Lite lift. Angles are measured from the 2D keypoints, "
            "not from this rig."
        )
```

- [ ] **Step 5: Wire the panels into Home**

Replace `src/webui/pages/home.py` with:

```python
"""Home — all six pipeline stages on one page, each polling at its own rate."""

from __future__ import annotations

import streamlit as st

from webui.components.rig3d import rig_panel
from webui.components.video import camera_panel, pose_panel


def render(engine) -> None:
    if engine is None:
        st.info("Press **▶ Start** to load the models and begin the routine.")
        return

    @st.fragment(run_every=0.12)
    def _camera() -> None:
        camera_panel(engine.snapshot())

    @st.fragment(run_every=0.12)
    def _pose() -> None:
        pose_panel(engine.snapshot())

    @st.fragment(run_every=1.0)
    def _rig() -> None:
        rig_panel(engine.snapshot())

    _camera()
    # Pose panel with the 3-D rig *beside* it, in one row (spec §components).
    pose_col, rig_col = st.columns([2, 1])
    with pose_col:
        _pose()
    with rig_col:
        _rig()
```

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/webui -q`
Expected: PASS (all UI tests, 21 total).

- [ ] **Step 7: Look at it**

Run: `WORKOUT_UI_ENGINE=fake uv run streamlit run src/webui/app.py`
Press **▶ Start** and verify: both video panels update continuously (the fake
frame's bright band sweeps left-right), the skeleton is drawn on the pose panel
with the 3-D rig beside it in the same row, the five confidence metrics
(nose / ears / shoulders) show ~0.92, and the 3-D rig renders and can be
rotated by dragging — the rotation must *survive* the 1 s refresh (constant
`key="rig3d"`; a changing key would remount the chart and reset the camera).

- [ ] **Step 8: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/webui tests/webui
git commit -m "feat(webui): camera, pose and 3D rig panels"
```

---

### Task 12: Home — scoring, LLM and voice panels

**Files:**
- Create: `src/webui/components/scoring.py`, `src/webui/components/llm_panel.py`, `src/webui/components/audio_panel.py`
- Modify: `src/webui/pages/home.py`
- Test: `tests/webui/test_scoring_panel.py`, `tests/webui/test_audio_panel.py`

**Interfaces:**
- Consumes: `EngineSnapshot.scoring`, `.llm`, `.voice`, `AudioClip`.
- Produces:
  - `scoring.tilt_gauge(measured, target, tolerance) -> go.Figure` — pure; the tolerance band is a green gauge step, the ±2× band amber.
  - `scoring.score_rows(components) -> list[tuple[str, int, int]]` — `(label_th, points, budget)` for duration/precision/stability. Pure.
  - `scoring.scoring_panel(snapshot) -> None`.
  - `llm_panel.llm_panel(snapshot) -> None`.
  - `audio_panel.clip_label(clip) -> str` — pure.
  - `audio_panel.audio_mime(fmt) -> str` — pure (`mp3` → `audio/mpeg`, else `audio/<fmt>`).
  - `audio_panel.player(clip, audio_dir) -> None` — resolves the clip's relative path against the session audio dir and renders `st.audio(..., format=audio_mime(clip.fmt))`; shared with the Log page.
  - `audio_panel.audio_panel(snapshot, audio_dir) -> None` — engine line + the latest clip's player.
  - `audio_panel.audio_archive(clips, audio_dir) -> None` — the replay list (newest first, capped at 12 rows with a "show all" expander); Home calls it from a separate 2 s fragment so replays are not reset by the 0.6 s feedback tick.

- [ ] **Step 1: Write the failing tests**

Create `tests/webui/test_scoring_panel.py`:

```python
import math

from webui.components.scoring import score_rows, tilt_gauge


def test_gauge_places_the_needle_at_the_measured_angle():
    fig = tilt_gauge(-31.2, -35.0, 10.0)
    assert fig.data[0].value == -31.2


def test_gauge_axis_spans_target_plus_minus_three_tolerances():
    fig = tilt_gauge(-31.2, -35.0, 10.0)
    assert fig.data[0].gauge.axis.range == (-65.0, -5.0)


def test_gauge_marks_the_in_target_band():
    steps = tilt_gauge(-31.2, -35.0, 10.0).data[0].gauge.steps
    in_band = [s for s in steps if s.range == (-45.0, -25.0)]
    assert len(in_band) == 1


def test_gauge_handles_a_nan_measurement():
    fig = tilt_gauge(float("nan"), -35.0, 10.0)
    assert fig.data[0].value == -35.0  # parks the needle on target
    assert fig.layout.annotations


def test_score_rows_are_thai_labelled_with_their_budgets():
    rows = score_rows({"duration": 42, "precision": 24, "stability": 18})
    assert rows == [
        ("ระยะเวลา", 42, 50),
        ("ความแม่นยำ", 24, 30),
        ("ความนิ่ง", 18, 20),
    ]


def test_score_rows_default_missing_components_to_zero():
    assert score_rows({}) == [
        ("ระยะเวลา", 0, 50),
        ("ความแม่นยำ", 0, 30),
        ("ความนิ่ง", 0, 20),
    ]
```

Create `tests/webui/test_audio_panel.py`:

```python
from engine.audio_archive import AudioClip
from webui.components.audio_panel import audio_mime, clip_label


def _clip(**kw):
    base = dict(
        clip_id="0007",
        kind="coach",
        text="เอียงศีรษะไปทางซ้ายอีกนิด",
        path="0007_coach.mp3",  # relative to the session audio dir
        ts=42.0,
        duration_s=2.4,
        fmt="mp3",
    )
    base.update(kw)
    return AudioClip(**base)


def test_label_shows_id_kind_and_duration():
    label = clip_label(_clip())
    assert "0007" in label
    assert "coach" in label
    assert "2.4s" in label


def test_label_includes_the_thai_text():
    assert "เอียงศีรษะ" in clip_label(_clip())


def test_long_text_is_truncated():
    label = clip_label(_clip(text="ก" * 200))
    assert "…" in label
    assert len(label) < 120


def test_unknown_duration_is_omitted_not_shown_as_zero():
    assert "0.0s" not in clip_label(_clip(duration_s=0.0))


def test_audio_mime_maps_mp3_to_mpeg_and_passes_others_through():
    assert audio_mime("mp3") == "audio/mpeg"
    assert audio_mime("wav") == "audio/wav"
    assert audio_mime("aiff") == "audio/aiff"
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run pytest tests/webui/test_scoring_panel.py tests/webui/test_audio_panel.py -q`
Expected: FAIL — missing modules.

- [ ] **Step 3: Implement `scoring.py`**

Create `src/webui/components/scoring.py`:

```python
"""Component 3: the measured angle and the rule-based score.

This is the panel that makes the rule base legible: a gauge showing the measured
head tilt against its tolerance band, the live violations with their Thai hints,
and the 100-point budget broken into its three components.
"""

from __future__ import annotations

import math

import plotly.graph_objects as go
import streamlit as st

from webui.components.stage_card import stage_card
from webui.format import fmt_deg, severity_bar

_BUDGET = (("duration", "ระยะเวลา", 50), ("precision", "ความแม่นยำ", 30),
           ("stability", "ความนิ่ง", 20))
_IN_BAND = "rgba(76, 201, 176, 0.45)"
_NEAR_BAND = "rgba(240, 180, 60, 0.25)"


def tilt_gauge(measured: float, target: float, tolerance: float) -> go.Figure:
    lo, hi = target - 3 * tolerance, target + 3 * tolerance
    is_nan = measured is None or (isinstance(measured, float) and math.isnan(measured))
    value = target if is_nan else float(measured)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number=dict(suffix="°"),
            gauge=dict(
                axis=dict(range=[lo, hi]),
                bar=dict(color="#e0e0e0", thickness=0.25),
                steps=[
                    dict(range=[target - 2 * tolerance, target + 2 * tolerance],
                         color=_NEAR_BAND),
                    dict(range=[target - tolerance, target + tolerance],
                         color=_IN_BAND),
                ],
                threshold=dict(
                    line=dict(color="#ff6b6b", width=3), thickness=0.85, value=target
                ),
            ),
        )
    )
    if is_nan:
        fig.add_annotation(
            text="no measurement (keypoints missing)", showarrow=False, y=-0.15
        )
    fig.update_layout(
        height=220, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def score_rows(components: dict) -> list[tuple[str, int, int]]:
    return [(label, int(components.get(key, 0)), budget)
            for key, label, budget in _BUDGET]


def scoring_panel(snapshot) -> None:
    s = snapshot.scoring
    status = "ok" if s.in_target else ("warn" if s.side else "pending")
    with stage_card(
        "3 · Angle measurement + rule-based scoring",
        status,
        f"{s.live_score}/100",
    ):
        tol = s.tolerance_deg if s.tolerance_deg is not None else 10.0
        left, right = st.columns([1.2, 1.0])
        with left:
            st.plotly_chart(
                tilt_gauge(
                    s.measured_deg,
                    s.target_deg if s.target_deg is not None else 0.0,
                    tol,
                ),
                width="stretch",
                key="gauge",
            )
            st.caption(
                f"head_lateral_tilt (2D-direct) · target {fmt_deg(s.target_deg)} "
                f"±{tol:.0f}° · neutral baseline "
                f"{fmt_deg(s.baseline_tilt_deg)}"
            )
        with right:
            st.markdown("🟢 **อยู่ในช่วงเป้าหมาย**" if s.in_target
                        else "🟠 **ยังไม่เข้าเป้าหมาย**")
            for label, points, budget in score_rows(s.live_components):
                st.progress(points / budget, text=f"{label} {points}/{budget}")
            st.caption(
                f"in-target {s.in_target_ms / 1000:.1f}s · drifts {s.drift_count} "
                f"· set {s.set_index + 1}"
            )
            if s.violations:
                st.markdown("**ข้อสังเกต**")
                for v in s.violations:
                    st.markdown(
                        f"`{severity_bar(v.severity)}` {v.detail_th}"
                    )
            if s.set_scores:
                st.markdown("**คะแนนแต่ละเซ็ต**  " +
                            " · ".join(f"{i + 1}: **{v}**"
                                       for i, v in enumerate(s.set_scores)))
```

- [ ] **Step 4: Implement `llm_panel.py`**

Create `src/webui/components/llm_panel.py`:

```python
"""Component 4: the on-device LLM that writes the Thai coaching message."""

from __future__ import annotations

import streamlit as st

from webui.components.stage_card import stage_card
from webui.format import fmt_ms


def llm_panel(snapshot) -> None:
    llm = snapshot.llm
    status = "active" if llm.busy else ("ok" if llm.results else "pending")
    with stage_card(
        "4 · Local LLM → Thai coaching text", status, fmt_ms(llm.last_latency_ms)
    ):
        st.caption(
            f"{llm.model} · submitted {llm.submits} · answered {llm.results} · "
            f"drop-stale (only the newest submission survives)"
        )
        if llm.last_text:
            st.markdown(f"### “{llm.last_text}”")
        else:
            st.info("The first coaching line appears a few seconds into the hold.")
        if llm.last_prompt:
            with st.expander(f"Prompt sent ({llm.last_kind})", expanded=False):
                st.code(llm.last_prompt, language="text")
```

- [ ] **Step 5: Implement `audio_panel.py`**

Create `src/webui/components/audio_panel.py`:

```python
"""Component 5: the TTS voice, and the replayable clip archive.

Live audio plays on the laptop's speakers (TTSWorker -> afplay). Everything
synthesized is also archived as MP3, and listed here so any clip can be replayed
in the browser afterwards.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from webui.components.stage_card import stage_card

_MAX_ROWS = 12
_TEXT_LIMIT = 60


def clip_label(clip) -> str:
    text = clip.text if len(clip.text) <= _TEXT_LIMIT else clip.text[:_TEXT_LIMIT] + "…"
    duration = f" · {clip.duration_s:.1f}s" if clip.duration_s > 0 else ""
    return f"{clip.clip_id} · {clip.kind}{duration} — {text}"


def audio_mime(fmt: str) -> str:
    """`st.audio` needs an explicit MIME type for non-wav data."""
    return "audio/mpeg" if fmt == "mp3" else f"audio/{fmt}"


def player(clip, audio_dir: Path | str) -> None:
    """Shared with the Log page. `clip.path` is relative to the session's
    audio dir, so resolve it first."""
    path = clip.resolve(audio_dir)
    if path.exists():
        st.audio(str(path), format=audio_mime(clip.fmt))
    else:
        st.caption(f"missing file: {path}")


def audio_panel(snapshot, audio_dir: Path | str) -> None:
    voice = snapshot.voice
    clips = list(voice.clips)
    status = "active" if voice.speaking else ("ok" if clips else "pending")
    with stage_card("5 · Voice (TTS) + replay archive", status, f"{len(clips)} clips"):
        st.caption(
            f"engine: **{voice.engine}** · plays on the laptop speakers, archived "
            f"as MP3 for replay"
        )
        if voice.last_clip is not None:
            st.markdown(f"**Latest:** {clip_label(voice.last_clip)}")
            player(voice.last_clip, audio_dir)
        if not clips:
            st.info("Cue clips are pre-synthesized at startup and appear here.")


def audio_archive(clips, audio_dir: Path | str) -> None:
    """The replay list. Home wraps this in its own 2 s fragment (slower than the
    0.6 s feedback tick) so a dozen `st.audio` players are not rebuilt on every
    coaching update. Reads `clips` fresh each call — never bind them as fragment
    arguments, Streamlit replays a fragment with the args of its *first* call."""
    if not clips:
        return
    st.markdown("**Archive**")
    newest = list(reversed(clips))
    for clip in newest[:_MAX_ROWS]:
        with st.expander(clip_label(clip), expanded=False):
            player(clip, audio_dir)
    if len(newest) > _MAX_ROWS:
        with st.expander(f"…{len(newest) - _MAX_ROWS} older clips"):
            for clip in newest[_MAX_ROWS:]:
                st.caption(clip_label(clip))
                player(clip, audio_dir)
```

- [ ] **Step 6: Wire them into Home**

In `src/webui/pages/home.py`, add the imports and two more fragments:

```python
from webui.components.audio_panel import audio_archive, audio_panel
from webui.components.llm_panel import llm_panel
from webui.components.scoring import scoring_panel
```

and inside `render`, after `_rig`:

```python
    @st.fragment(run_every=0.25)
    def _scoring() -> None:
        scoring_panel(engine.snapshot())

    @st.fragment(run_every=0.6)
    def _feedback() -> None:
        snapshot = engine.snapshot()
        left, right = st.columns(2)
        with left:
            llm_panel(snapshot)
        with right:
            audio_panel(snapshot, engine.session().audio_dir)

    @st.fragment(run_every=2.0)
    def _archive() -> None:
        # Slower than `_feedback` so replaying a clip is not interrupted; reads
        # `engine.clips()` itself rather than taking them as an argument.
        audio_archive(engine.clips(), engine.session().audio_dir)
```

and call them after the pose/rig row: `_camera()`, the `[2, 1]` pose/rig row, then `_scoring()`, `_feedback()`, `_archive()`.

- [ ] **Step 7: Run the tests**

Run: `uv run pytest tests/webui -q`
Expected: PASS (32 tests).

- [ ] **Step 8: Look at it**

Run: `WORKOUT_UI_ENGINE=fake uv run streamlit run src/webui/app.py`, press Start,
and verify: the gauge needle oscillates around the target with the green band
visible, the score bars fill, the violation line appears when the needle leaves
the band, the LLM panel shows a Thai sentence and an expandable prompt, and the
voice panel shows the empty-archive message (FakeEngine synthesizes nothing).

- [ ] **Step 9: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/webui tests/webui
git commit -m "feat(webui): scoring gauge, LLM feed and voice archive panels"
```

---

### Task 13: Home — the routine timeline

**Files:**
- Create: `src/webui/components/timeline.py`
- Modify: `src/webui/pages/home.py`
- Test: `tests/webui/test_timeline_panel.py`

**Interfaces:**
- Consumes: `engine.timeline()` (a `tuple[TimelineEntry, ...]`), `engine.events_since(0)`, `snapshot.routine.t0`, `engine.timeline.merge_timeline`, `timeline_duration_s`.
- Produces:
  - `timeline.timeline_figure(rows, total_s) -> go.Figure` — one horizontal bar trace per done/pending row, *two* for the active row (filled `duration_s * progress` + dim remainder), plus one marker scatter (only when markers exist). Pure, tested.
  - `timeline.upcoming(rows, limit=3) -> list` — the next `limit` pending rows. Pure, tested.
  - `timeline.marker_symbol(kind) -> str` — pure, tested.
  - `timeline.timeline_panel(engine, snapshot, now) -> None`.

- [ ] **Step 1: Write the failing test**

Create `tests/webui/test_timeline_panel.py`:

```python
import pytest

from engine.events import STAGE_VOICE, EventKind, PipelineEvent
from engine.timeline import merge_timeline, plan_timeline, timeline_duration_s
from routine import RoutineConfig
from webui.components.timeline import marker_symbol, timeline_figure, upcoming

CFG = RoutineConfig(hold_s=10.0, order=("left", "right"), countdown_s=3)


def _rows(now=0.0, events=()):
    entries = plan_timeline(CFG)
    return merge_timeline(entries, events, t0=0.0, now=now), entries


def _n_bars(rows):
    # done/pending -> 1 bar, active -> filled + remainder
    return sum(2 if r.status == "active" else 1 for r in rows)


def test_figure_has_one_bar_per_segment_and_two_for_the_active_one():
    rows, entries = _rows(now=5.0)
    fig = timeline_figure(rows, timeline_duration_s(entries))
    assert sum(1 for r in rows if r.status == "active") == 1
    assert len(fig.data) == _n_bars(rows) == len(entries) + 1


def test_active_segment_bar_is_scaled_by_progress():
    rows, entries = _rows(now=5.0)
    active = next(r for r in rows if r.status == "active")
    fig = timeline_figure(rows, timeline_duration_s(entries))
    filled = next(t for t in fig.data if t.name == active.entry.key)
    remainder = next(t for t in fig.data if t.name == f"{active.entry.key}_remaining")
    expected = active.entry.duration_s * active.progress
    assert filled.x[0] == pytest.approx(expected)
    assert filled.base[0] == pytest.approx(active.entry.offset_s)
    assert remainder.base[0] == pytest.approx(active.entry.offset_s + expected)
    assert filled.x[0] + remainder.x[0] == pytest.approx(active.entry.duration_s)


def test_markers_add_a_single_scatter_trace():
    ev = PipelineEvent(
        seq=1, ts=6.0, elapsed_s=6.0, kind=EventKind.TTS_SPEAK.value,
        stage=STAGE_VOICE, message="ดีมาก", data={},
    )
    rows, entries = _rows(now=8.0, events=[ev])
    fig = timeline_figure(rows, timeline_duration_s(entries))
    assert len(fig.data) == _n_bars(rows) + 1
    assert fig.data[-1].mode == "markers"


def test_done_active_and_pending_segments_get_distinct_colors():
    rows, entries = _rows(now=5.0)
    fig = timeline_figure(rows, timeline_duration_s(entries))
    colors = {trace.marker.color for trace in fig.data}
    assert len(colors) >= 3


def test_x_axis_spans_the_whole_routine():
    rows, entries = _rows(now=0.0)
    total = timeline_duration_s(entries)
    fig = timeline_figure(rows, total)
    assert fig.layout.xaxis.range == (0, total)


def test_upcoming_returns_the_next_pending_rows_in_order():
    rows, _ = _rows(now=5.0)
    nxt = upcoming(rows, limit=2)
    assert [r.entry.key for r in nxt] == ["set0_transition", "set1_countdown"]


def test_upcoming_is_empty_at_the_end():
    rows, _ = _rows(now=10_000.0)
    assert upcoming(rows) == []


def test_marker_symbols_differ_per_event_kind():
    assert marker_symbol(EventKind.TTS_SPEAK.value) != marker_symbol(
        EventKind.DRIFT.value
    )
    assert marker_symbol("unknown_kind")  # never empty
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run pytest tests/webui/test_timeline_panel.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'webui.components.timeline'`.

- [ ] **Step 3: Implement `timeline.py`**

Create `src/webui/components/timeline.py`:

```python
"""Component 6: the whole-routine timeline.

Shows what *will* happen across one exercise (countdown, hold, switch sides,
summary) with the completed part filled in, the active segment's progress, and
every dynamic event — spoken cue, coaching line, drift, bad framing — pinned
where it actually landed.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from engine.events import EventKind
from engine.timeline import merge_timeline, timeline_duration_s
from webui.components.stage_card import stage_card
from webui.format import fmt_clock, phase_th

_STATUS_COLOR = {
    "done": "#2f6f5e",
    "active": "#4cc9b0",
    "pending": "#3a3f4b",
}
_KIND_ALPHA = {"countdown": 0.75, "hold": 1.0, "transition": 0.55, "summary": 0.7}

_MARKER_SYMBOL = {
    EventKind.TTS_CUE.value: "🔊",
    EventKind.TTS_SPEAK.value: "💬",
    EventKind.LLM_RESULT.value: "🧠",
    EventKind.DRIFT.value: "⚠️",
    EventKind.VIEW_INVALID.value: "📐",
    EventKind.SET_COMPLETE.value: "🏁",
}


def marker_symbol(kind: str) -> str:
    return _MARKER_SYMBOL.get(kind, "•")


def upcoming(rows, limit: int = 3) -> list:
    return [r for r in rows if r.status == "pending"][:limit]


def timeline_figure(rows, total_s: float) -> go.Figure:
    fig = go.Figure()

    def _bar(e, x, base, color, name):
        return go.Bar(
            x=[x],
            y=["routine"],
            base=[base],
            orientation="h",
            marker=dict(
                color=color,
                opacity=_KIND_ALPHA.get(e.kind, 0.8),
                line=dict(color="rgba(255,255,255,0.15)", width=1),
            ),
            hovertemplate=(
                f"{e.label_en}<br>{e.label_th}<br>"
                f"{e.offset_s:.0f}s → {e.offset_s + e.duration_s:.0f}s"
                "<extra></extra>"
            ),
            showlegend=False,
            name=name,
            width=0.55,
        )

    for row in rows:
        e = row.entry
        if row.status == "active":
            # Filled part grows with progress; the dim remainder keeps the
            # segment's footprint so the strip never looks shorter than it is.
            filled = e.duration_s * row.progress
            fig.add_trace(_bar(e, filled, e.offset_s, _STATUS_COLOR["active"], e.key))
            fig.add_trace(
                _bar(
                    e,
                    e.duration_s - filled,
                    e.offset_s + filled,
                    _STATUS_COLOR["pending"],
                    f"{e.key}_remaining",
                )
            )
        else:
            fig.add_trace(
                _bar(e, e.duration_s, e.offset_s, _STATUS_COLOR[row.status], e.key)
            )

    marks = [(m, r) for r in rows for m in r.markers]
    if marks:
        fig.add_trace(
            go.Scatter(
                x=[m.offset_s for m, _ in marks],
                y=["routine"] * len(marks),
                mode="markers",
                marker=dict(size=11, color="#f7d774", symbol="diamond"),
                text=[f"{marker_symbol(m.kind)} {m.label}" for m, _ in marks],
                hovertemplate="%{text}<br>%{x:.1f}s<extra></extra>",
                showlegend=False,
            )
        )

    fig.update_layout(
        barmode="overlay",  # bars carry their own `base`, so overlay == stacked
        height=140,
        margin=dict(l=8, r=8, t=8, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, total_s],
            title="seconds into the routine",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
        ),
        yaxis=dict(visible=False),
    )
    return fig


def timeline_panel(engine, snapshot, now: float) -> None:
    entries = engine.timeline()
    total = timeline_duration_s(entries)
    t0 = snapshot.routine.t0
    rows = merge_timeline(
        entries,
        engine.events_since(0) if t0 is not None else [],
        t0=t0 if t0 is not None else now,
        now=now,
    )
    active = next((r for r in rows if r.status == "active"), None)
    badge = f"{fmt_clock(snapshot.elapsed_s)} / {fmt_clock(total)}"
    with stage_card("6 · Routine timeline", "active" if active else "pending", badge):
        st.plotly_chart(
            timeline_figure(rows, total),
            width="stretch",
            key="timeline",
        )
        cols = st.columns([2, 3])
        with cols[0]:
            st.markdown(
                f"**ตอนนี้:** {phase_th(snapshot.routine.phase)}"
                + (f" · {snapshot.routine.side}" if snapshot.routine.side else "")
            )
            if active is not None:
                st.progress(active.progress, text=active.entry.label_th)
        with cols[1]:
            st.markdown("**ถัดไป**")
            nxt = upcoming(rows)
            if not nxt:
                st.caption("— จบรายการแล้ว —")
            for row in nxt:
                st.caption(
                    f"{fmt_clock(row.entry.offset_s)} · {row.entry.label_th} "
                    f"({row.entry.label_en})"
                )
```

- [ ] **Step 4: Wire it into Home**

In `src/webui/pages/home.py` add:

```python
import time

from webui.components.timeline import timeline_panel
```

and a fragment (called last, so the strip sits at the bottom of the page):

```python
    @st.fragment(run_every=0.4)
    def _timeline() -> None:
        timeline_panel(engine, engine.snapshot(), time.monotonic())
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/webui -q`
Expected: PASS (39 tests).

- [ ] **Step 6: Look at it**

Run: `WORKOUT_UI_ENGINE=fake uv run streamlit run src/webui/app.py`, press Start,
and watch a full fake routine. Verify: the strip fills left to right, the active
segment visibly grows (filled part + dim remainder) and its colour differs from
completed and pending ones, diamond markers appear
where cues and coaching fired (hover shows the Thai text), the "ถัดไป" list
advances, and the whole thing reaches the summary segment.

- [ ] **Step 7: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/webui tests/webui
git commit -m "feat(webui): whole-routine timeline with live event markers"
```

---

### Task 14: The Log page

**Files:**
- Modify: `src/webui/pages/log.py`
- Create: `src/webui/logdata.py`
- Test: `tests/webui/test_logdata.py`

**Interfaces:**
- Consumes: `engine.events_since(0)`, `engine.metrics()`, `engine.session()`, `SessionPaths.list_sessions`, `AudioArchive.load_index`.
- Produces (all pure, in `logdata.py`):
  - `event_rows(events) -> list[dict]` — keys `seq, time, stage, kind, message, data`.
  - `filter_rows(rows, stages, kinds, query) -> list[dict]` — empty filter lists mean "no filter"; `query` matches case-insensitively against `message` and `kind`.
  - `metrics_frame(rows) -> pandas.DataFrame` — columns `t, tilt_deg, target_deg, upper, lower, in_target, set_index, score`.
  - `load_session(session: SessionPaths) -> dict` with keys `events` (list[dict]), `metrics` (DataFrame), `clips` (tuple), `manifest` (dict) — reads a *past* run from disk so finished demos can be reviewed.

- [ ] **Step 1: Write the failing test**

Create `tests/webui/test_logdata.py`:

```python
import json

from engine.events import STAGE_LLM, STAGE_ROUTINE, EventKind, PipelineEvent
from engine.session import SessionPaths
from engine.state import MetricSeries
from webui.logdata import event_rows, filter_rows, load_session, metrics_frame


def _ev(seq, kind, stage, message, elapsed=1.0):
    return PipelineEvent(
        seq=seq, ts=100.0 + elapsed, elapsed_s=elapsed, kind=kind,
        stage=stage, message=message, data={"x": seq},
    )


def _events():
    return [
        _ev(1, EventKind.SET_STARTED.value, STAGE_ROUTINE, "set 1 · left", 0.5),
        _ev(2, EventKind.LLM_RESULT.value, STAGE_LLM, "ดีมากค่ะ", 12.25),
    ]


def test_event_rows_expose_seq_time_stage_kind_message():
    rows = event_rows(_events())
    assert rows[0]["seq"] == 1
    assert rows[0]["stage"] == "routine"
    assert rows[1]["kind"] == "llm_result"
    assert rows[1]["time"] == "00:12"


def test_filter_by_stage():
    rows = filter_rows(event_rows(_events()), stages=["llm"], kinds=[], query="")
    assert [r["seq"] for r in rows] == [2]


def test_filter_by_kind():
    rows = filter_rows(
        event_rows(_events()), stages=[], kinds=["set_started"], query=""
    )
    assert [r["seq"] for r in rows] == [1]


def test_filter_by_free_text_is_case_insensitive():
    rows = filter_rows(event_rows(_events()), stages=[], kinds=[], query="SET 1")
    assert [r["seq"] for r in rows] == [1]


def test_empty_filters_return_everything():
    assert len(filter_rows(event_rows(_events()), [], [], "")) == 2


def test_metrics_frame_adds_the_tolerance_band_columns():
    series = MetricSeries()
    series.append(0.0, -30.0, -35.0, 10.0, True, 0, 60)
    frame = metrics_frame(series.rows())
    assert list(frame.columns) == [
        "t", "tilt_deg", "target_deg", "upper", "lower", "in_target",
        "set_index", "score",
    ]
    assert frame["upper"][0] == -25.0
    assert frame["lower"][0] == -45.0


def test_metrics_frame_on_no_rows_is_empty_but_typed():
    frame = metrics_frame([])
    assert frame.empty
    assert "tilt_deg" in frame.columns


def test_load_session_reads_a_finished_run_from_disk(tmp_path):
    session = SessionPaths.create(tmp_path, session_id="run1")
    session.events_path.write_text(
        json.dumps(
            {
                "seq": 1, "ts": 1.0, "elapsed_s": 1.0, "kind": "set_started",
                "stage": "routine", "message": "set 1", "data": {},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    session.metrics_path.write_text(
        "t,tilt_deg,target_deg,tolerance_deg,in_target,set_index,score\n"
        "0.0,-30.0,-35.0,10.0,True,0,60\n",
        encoding="utf-8",
    )
    session.write_manifest({"overall": 84})
    loaded = load_session(session)
    assert loaded["manifest"]["overall"] == 84
    assert loaded["events"][0]["kind"] == "set_started"
    assert loaded["metrics"]["upper"][0] == -25.0
    assert loaded["clips"] == ()


def test_load_session_tolerates_a_run_with_no_artifacts(tmp_path):
    session = SessionPaths.create(tmp_path, session_id="empty")
    loaded = load_session(session)
    assert loaded["events"] == []
    assert loaded["metrics"].empty
    assert loaded["manifest"] == {}
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run pytest tests/webui/test_logdata.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'webui.logdata'`.

- [ ] **Step 3: Implement `logdata.py`**

Create `src/webui/logdata.py`:

```python
"""Pure data shaping for the Log page — no Streamlit, so it is unit-testable.

Reads either the live engine's in-memory stream or a finished run's artifacts
from `runs/<id>/`, and normalizes both into the same rows/frames.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from engine.audio_archive import AudioArchive
from webui.format import fmt_clock

_METRIC_COLUMNS = [
    "t",
    "tilt_deg",
    "target_deg",
    "upper",
    "lower",
    "in_target",
    "set_index",
    "score",
]


def event_rows(events) -> list[dict]:
    return [
        {
            "seq": e.seq,
            "time": fmt_clock(e.elapsed_s),
            "stage": e.stage,
            "kind": e.kind,
            "message": e.message,
            "data": json.dumps(e.data, ensure_ascii=False) if e.data else "",
        }
        for e in events
    ]


def filter_rows(
    rows: list[dict], stages: list[str], kinds: list[str], query: str
) -> list[dict]:
    needle = (query or "").strip().lower()
    out = []
    for row in rows:
        if stages and row["stage"] not in stages:
            continue
        if kinds and row["kind"] not in kinds:
            continue
        if needle and needle not in f"{row['message']} {row['kind']}".lower():
            continue
        out.append(row)
    return out


def _frame_from_records(records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=_METRIC_COLUMNS)
    frame = pd.DataFrame(records)
    frame["upper"] = frame["target_deg"] + frame["tolerance_deg"]
    frame["lower"] = frame["target_deg"] - frame["tolerance_deg"]
    return frame[_METRIC_COLUMNS]


def metrics_frame(rows) -> pd.DataFrame:
    """`rows` are MetricRow dataclasses from MetricSeries.rows()."""
    return _frame_from_records(
        [
            {
                "t": r.t,
                "tilt_deg": r.tilt_deg,
                "target_deg": r.target_deg,
                "tolerance_deg": r.tolerance_deg,
                "in_target": r.in_target,
                "set_index": r.set_index,
                "score": r.score,
            }
            for r in rows
        ]
    )


def load_session(session) -> dict:
    """Read a finished run's artifacts back off disk."""
    events: list[dict] = []
    if session.events_path.exists():
        for line in session.events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            events.append(
                {
                    "seq": raw["seq"],
                    "time": fmt_clock(raw.get("elapsed_s", 0.0)),
                    "stage": raw.get("stage", ""),
                    "kind": raw.get("kind", ""),
                    "message": raw.get("message", ""),
                    "data": json.dumps(raw.get("data", {}), ensure_ascii=False)
                    if raw.get("data")
                    else "",
                }
            )

    if session.metrics_path.exists():
        raw_frame = pd.read_csv(session.metrics_path)
        metrics = _frame_from_records(raw_frame.to_dict("records"))
    else:
        metrics = pd.DataFrame(columns=_METRIC_COLUMNS)

    return {
        "events": events,
        "metrics": metrics,
        "clips": AudioArchive.load_index(session.audio_dir),
        "manifest": session.read_manifest(),
    }
```

- [ ] **Step 4: Implement the Log page**

Replace `src/webui/pages/log.py` with:

```python
"""Log — the full event stream, angle history, per-set scores and audio archive,
for the live run or any previous one under `runs/`."""

from __future__ import annotations

import streamlit as st

from engine.session import SessionPaths
from webui.components.audio_panel import clip_label, player
from webui.logdata import event_rows, filter_rows, load_session, metrics_frame
from webui.runtime import _runs_dir


def render(engine) -> None:
    sessions = SessionPaths.list_sessions(_runs_dir())
    live_id = engine.session().session_id if engine is not None else None
    options = ["▶ live"] if engine is not None else []
    options += [s.session_id for s in sessions if s.session_id != live_id]
    if not options:
        st.info("No sessions yet. Start a routine on the Home page.")
        return

    choice = st.selectbox("Session", options=options, key="log_session")

    if choice == "▶ live":
        _render_live(engine)
    else:
        session = next(s for s in sessions if s.session_id == choice)
        _render_recorded(session)


def _render_live(engine) -> None:
    session = engine.session()

    @st.fragment(run_every=1.0)
    def _body() -> None:
        # Incremental: only the events newer than `log_seq` are pulled each tick
        # and appended to the accumulated list in session_state.
        new = engine.events_since(st.session_state["log_seq"])
        if new:
            st.session_state["log_events"].extend(event_rows(new))
            st.session_state["log_seq"] = new[-1].seq
        rows = st.session_state["log_events"]
        frame = metrics_frame(engine.metrics().rows())
        set_scores = engine.snapshot().scoring.set_scores
        _render_body(rows, frame, engine.clips(), {}, session, set_scores)

    _body()
    # Downloads sit outside the 1 s fragment: a download_button re-reads its
    # file on every render, and the files grow for the whole routine.
    _render_downloads(session)


def _render_recorded(session) -> None:
    data = load_session(session)
    _render_body(
        data["events"],
        data["metrics"],
        data["clips"],
        data["manifest"],
        session,
        tuple(data["manifest"].get("set_scores", ())),
    )
    _render_downloads(session)


def _render_body(rows, frame, clips, manifest, session, set_scores=()) -> None:
    top = st.columns(4)
    top[0].metric("Events", len(rows))
    top[1].metric("Metric samples", len(frame))
    top[2].metric("Audio clips", len(clips))
    top[3].metric("Overall", manifest.get("overall", "—"))

    if set_scores:
        st.markdown(
            "**Per-set scores:** "
            + " · ".join(f"{i + 1}: **{v}**" for i, v in enumerate(set_scores))
        )
    if manifest.get("summary_th"):
        st.info(manifest["summary_th"])

    st.subheader("Angle history")
    if frame.empty:
        st.caption("No measurements recorded yet.")
    else:
        st.line_chart(
            frame.set_index("t")[["tilt_deg", "target_deg", "upper", "lower"]],
            height=280,
        )
        st.caption(
            "measured head_lateral_tilt against the target and its tolerance band"
        )

    st.subheader("Events")
    stages = sorted({r["stage"] for r in rows})
    kinds = sorted({r["kind"] for r in rows})
    filters = st.columns([2, 2, 3])
    picked_stages = filters[0].multiselect("Stage", stages, key="log_stages")
    picked_kinds = filters[1].multiselect("Kind", kinds, key="log_kinds")
    query = filters[2].text_input("Search", key="log_query", placeholder="text…")
    filtered = filter_rows(rows, picked_stages, picked_kinds, query)
    st.dataframe(filtered, width="stretch", height=340, hide_index=True)

    st.subheader("Audio archive")
    if not clips:
        st.caption("No clips archived for this session.")
    for clip in reversed(list(clips)):
        with st.expander(clip_label(clip)):
            player(clip, session.audio_dir)  # relative path -> audio_dir, MIME set
            st.code(str(clip.resolve(session.audio_dir)), language="text")


def _render_downloads(session) -> None:
    """Rendered once per page run, outside any fragment. Files are read lazily
    so a missing artifact simply hides its button."""
    st.subheader("Downloads")
    dl = st.columns(3)
    artifacts = (
        (dl[0], "events.jsonl", session.events_path),
        (dl[1], "metrics.csv", session.metrics_path),
        (dl[2], "manifest.json", session.manifest_path),
    )
    for col, label, path in artifacts:
        if path.exists():
            col.download_button(
                label,
                path.read_bytes(),
                file_name=f"{session.session_id}-{label}",
                key=f"dl_{label}",
            )
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/webui -q`
Expected: PASS (48 tests).

- [ ] **Step 6: Look at it**

Run: `WORKOUT_UI_ENGINE=fake uv run streamlit run src/webui/app.py`, press Start,
let the fake routine run ~30 s, then open the **Log** page. Verify: the event
table populates incrementally (every 1 s, via `log_seq`) and the filters narrow
it, the per-set scores line appears as sets complete, the angle chart shows the
measured line oscillating inside the band, the download buttons sit below the
live body and do not flicker, and the session dropdown lists `▶ live`.

- [ ] **Step 7: Lint and commit**

```bash
uv run ruff check && uv run ruff format
git add src/webui tests/webui
git commit -m "feat(webui): log page with event stream, angle history and replay"
```

---

## Phase 4 — Cutover and demo hardening

### Task 15: Retire the OpenCV app

**Files:**
- Delete: `src/app.py`, `src/screens.py`, `src/selector.py`, `src/render.py`, `src/test_2D_3D.py`, `tests/pipeline/test_render.py`, `tests/office_syndrome/test_app_loop.py`, `tests/office_syndrome/test_screens.py` (does `from screens import …`; 7 tests that only exercise the deleted OpenCV screens)
- Modify: `main.py`, `README.md`, `CLAUDE.md`, `tests/README.md`, `notebooks/_generate_stretch_notebooks.py` (+ the generated `notebooks/**/*.ipynb`)
- Test: `tests/webui/test_entrypoint.py`

**Interfaces:**
- Consumes: the working dashboard from Tasks 10-14.
- Produces: `main.build_command(argv: list[str]) -> list[str]` — the `streamlit run` command line; `main.main()` executes it and propagates the exit code.

- [ ] **Step 1: Confirm the dashboard is the only entry point that matters**

Run:
```bash
grep -rnE "\bimport (screens|render|app|selector|test_2D_3D)\b|from (screens|render|app|selector) import" \
  --include='*.py' --include='*.ipynb' src tests scripts notebooks src/evaluation main.py
```
Expected: `main.py:1`, the files being deleted (including
`tests/office_syndrome/test_screens.py`), and the `from render import SKELETON`
hits in `notebooks/` that Step 5b fixes. If a `scripts/*.py` or
`src/evaluation/*.py` imports `render`, port the needed helper into
`engine/overlay.py` first — do not leave a broken script behind.

- [ ] **Step 2: Write the failing entry-point test**

Create `tests/webui/test_entrypoint.py`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from main import build_command  # noqa: E402


def test_command_runs_the_dashboard_module():
    cmd = build_command([])
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert cmd[4].endswith("src/webui/app.py")


def test_extra_args_are_forwarded_to_streamlit():
    cmd = build_command(["--server.port", "8600"])
    assert cmd[-2:] == ["--server.port", "8600"]


def test_app_path_is_absolute_so_cwd_does_not_matter():
    assert Path(build_command([])[4]).is_absolute()
```

- [ ] **Step 3: Run it and confirm it fails**

Run: `uv run pytest tests/webui/test_entrypoint.py -q`
Expected: FAIL — `ImportError: cannot import name 'build_command' from 'main'`.

- [ ] **Step 4: Rewrite `main.py`**

```python
"""Launch the Workout AI dashboard.

    uv run python main.py                       # default port
    uv run python main.py --server.port 8600    # extra args go to streamlit

Equivalent to `uv run streamlit run src/webui/app.py`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent / "src" / "webui" / "app.py"


def build_command(argv: list[str]) -> list[str]:
    return [sys.executable, "-m", "streamlit", "run", str(APP_PATH), *argv]


def main() -> int:
    return subprocess.call(build_command(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Delete the OpenCV UI**

```bash
git rm --quiet src/app.py src/screens.py src/selector.py src/render.py \
  src/test_2D_3D.py tests/pipeline/test_render.py \
  tests/office_syndrome/test_app_loop.py tests/office_syndrome/test_screens.py
```

- [ ] **Step 5b: Repoint the notebooks' `SKELETON` import**

`notebooks/_generate_stretch_notebooks.py:162` emits `from render import SKELETON`
into every generated notebook, and the hand-written ones
(`neck_stretch_*`, `squat_*`) carry the same line. `engine/overlay.py` re-exports
`SKELETON` since Task 7, so:

1. In the generator, change line 162 to
   `from engine.overlay import SKELETON  # COCO-17 bones`.
2. Regenerate the five templated notebooks (the script only writes JSON, it loads
   no model): `uv run python notebooks/_generate_stretch_notebooks.py`.
3. The hand-written notebooks are not produced by the generator; patch them in
   place (both forms the JSON may contain):
   ```bash
   grep -rl "from render import" notebooks --include='*.ipynb' \
     | xargs sed -i '' 's/from render import SKELETON/from engine.overlay import SKELETON/g'
   ```
4. Verify: `grep -rn "from render import" notebooks src tests scripts` prints
   nothing. `git diff --stat notebooks` should show only the import line changing
   in each notebook (plus the generator); if the regenerated notebooks differ
   elsewhere, the template had drifted from what is checked in — keep the
   regenerated version, it is the source of truth.

- [ ] **Step 6: Run the suite**

Run: `uv run pytest -q -k "not smoke"`
Expected: PASS. If a test fails on a missing `render`/`screens` import, that
module still had a consumer — port the helper into `engine/overlay.py` rather
than restoring the file.

- [ ] **Step 7: Rewrite the README run section**

Replace the `## Run` section of `README.md` with:

````markdown
## Run

```bash
uv run python main.py                 # opens the dashboard at http://localhost:8501
```

The dashboard has two pages in the left rail (**Home**, **Log**) and a
**◀ Minimize** button that collapses it.

- **Home** shows the whole pipeline live: the camera feed, the pose model's
  COCO-17 rig (plus a visualization-only 3D lift), the measured neck angle
  against its rule-based target band, the Thai coaching text the local LLM
  produced, the synthesized voice clips (replayable), and a timeline of the
  entire routine with every event marked where it happened.
- **Log** holds the full event stream, the angle history chart, the per-set
  scores and the audio archive — for the live run or any previous one under
  `runs/`.

Pick the camera source in the control bar: `webcam` (this laptop) or `ip` plus
the URL printed by the Android **IP Webcam** app, e.g.
`http://192.168.1.42:8080/video`. Press **▶ Start** to load the models and begin.

Rehearse with no camera and no models:

```bash
WORKOUT_UI_ENGINE=fake uv run python main.py
```

Every run writes `runs/<timestamp>/` containing `events.jsonl`, `metrics.csv`,
`manifest.json` and `audio/` (one MP3 per spoken line).
````

Delete the README's OpenCV-specific bullets (Start screen / Positioning /
Countdown / Hold / Quit key list) and the `test_2D_3D.py` diagnostic line, and
update the IP-webcam section's second command (`uv run python main.py --source
ip --url …`, README ~line 35) to `uv run python main.py` with a comment that the
`ip` source and URL are chosen in the control bar, and rewrite the following
sentence ("With no `--source` flag, both entry points default to the local
webcam") — the `--source` flag no longer exists; only `python -m camera` still
takes `--url`.

- [ ] **Step 8: Update `CLAUDE.md`**

Rewrite these sections to match reality:
- **Project**: the entry point is the Streamlit dashboard (`main.py` → `src/webui/app.py`); the pipeline lives in `src/engine/`; the squat mode and the compression research track are gone.
- **"Two exercise modes coexist" paragraph**: there is one mode now. Delete the
  "Squat coaching (rep-based, preserved)" bullet and every "parked" / "still
  intact" / "re-expose squats" phrasing — squat mode was deleted in Task 2, not
  parked. The same applies to the "Data flow for the parked squat mode" block
  and the `SquatFSM` / `rules_squat` paragraphs under "Phase detection and
  scoring", and the `RepAnalysis` branch in "LLM feedback".
- **Commands**: `uv run python main.py` now launches Streamlit (say so in the
  trailing comment); delete the `main.py --source ip --url …`, `--tts gemini`,
  and `uv run python src/test_2D_3D.py` lines; add
  `WORKOUT_UI_ENGINE=fake uv run python main.py`,
  `uv run streamlit run src/webui/app.py`, and
  `uv run python scripts/demo_check.py` (Task 16). Drop the "(169)" from the
  `uv run pytest` comment — the count is filled in by Task 16's final step, not
  here. Replace `uv run pytest tests/office_syndrome` 's "(pipeline / squat /
  office_syndrome)" with the four live sections.
- **Architecture**: replace the OpenCV data-flow block with the engine/UI split —
  `PipelineEngine` (daemon thread) publishing `EngineSnapshot` / `EventLog` /
  `MetricSeries`, consumed by `st.fragment` pollers; keep the per-frame stage
  chain as-is since it is unchanged.
- **Threading model**: now four daemon threads — capture, `PipelineEngine._loop`
  (the engine thread: owns pose/measure/score and publishes `EngineSnapshot`),
  `LLMWorker._loop`, `TTSWorker._loop`; the Streamlit script thread is a
  read-only consumer. Remove the "main loop owns cv2 GUI" note and replace it
  with "no module under `src/engine/` may import Streamlit; no module under
  `src/webui/` may import a model".
- **Testing notes**: sections are now `tests/pipeline`, `tests/office_syndrome`,
  `tests/engine`, `tests/webui` — `tests/squat` and `tests/compression` are
  gone. Remove `test_render`, `test_app_loop` and `test_screens` from the
  pure-logic list and the `tests/README.md` inventory sentence; add the
  `tests/engine/*` and `tests/webui/*` files (all pure-logic: `FakeEngine`, no
  weights). Leave the total count placeholder alone — Task 16 Step 9 fills it.
- **Development workflow → Jupyter**: stage 2 "overlay the COCO skeleton from
  `render.SKELETON`" → `engine.overlay.SKELETON`; stage 5 "call
  `ThaiCoachLLM.generate(rep)` … hand-built `RepAnalysis`" → `generate(payload,
  exercise=…)` with a hand-built `HoldAnalysis` or `LiveSnapshot`; in the
  notebook conventions drop the "mirrors `Renderer._overlay_attention`" clause
  (keep the `cmap="jet"` advice) and change "draw bones with `SKELETON` from
  `render.py`" to `engine/overlay.py`.
- **Repo conventions**: add the new spec + plan paths; the `tests/README.md`
  per-section counts are also refreshed by Task 16 Step 9.

- [ ] **Step 9: Update `tests/README.md`**

Add the `tests/engine/` and `tests/webui/` sections with a one-line description
per file, and delete the entries for `test_render.py`, `test_app_loop.py`,
`test_screens.py`, `tests/squat/` and `tests/compression/`. Do not hand-edit
the per-section counts yet — Task 16 Step 9 sets them from collected output.

- [ ] **Step 10: Verify the real entry point end to end**

Run: `uv run python main.py`
In the browser: pick `webcam`, press **▶ Start**, and confirm the load steps
progress to Running, the video panels show you, the skeleton tracks, the gauge
responds when you tilt your head, spoken Thai cues play through the speakers, MP3
clips appear in the voice panel, and the timeline advances. Complete one full
4-set routine, then check `runs/<timestamp>/` contains all four artifacts.

- [ ] **Step 11: Commit**

```bash
uv run ruff check && uv run ruff format
git add -A
git commit -m "refactor: retire the OpenCV app; the dashboard is the entry point"
```

---

### Task 16: Demo hardening and the presentation runbook

**Files:**
- Create: `scripts/demo_check.py`, `docs/demo/2026-08-23-presentation-runbook.md`
- Modify: `src/engine/engine.py` (actionable load failures), `src/webui/runtime.py` (surface them)
- Test: `tests/engine/test_engine.py` (extend), `tests/webui/test_preflight.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `engine.engine.EngineStartupError(RuntimeError)` — raised with an actionable message when a stage cannot load; the engine catches it, marks the step `failed`, sets `status="error"`, and keeps the process alive.
  - `scripts/demo_check.py::preflight() -> list[tuple[str, bool, str]]` — `(check, ok, hint)` rows; `main()` prints them and exits non-zero if any required check fails.
  - Runbook doc with the pre-demo checklist, the fallback ladder, and the talk track for each panel.

- [ ] **Step 1: Write the failing hardening tests**

Append to `tests/engine/test_engine.py`:

```python
def test_a_failed_model_load_lands_in_error_with_an_actionable_message(tmp_path):
    deps = _deps()
    broken = EngineDeps(
        make_capture=deps.make_capture,
        make_pose2d=lambda: (_ for _ in ()).throw(RuntimeError("no ONNX weights")),
        make_pose3d=deps.make_pose3d,
        make_llm=deps.make_llm,
        make_tts=deps.make_tts,
        audio_player=deps.audio_player,
        encoder=deps.encoder,
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=broken)
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "error":
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.status == "error"
        assert "pose2d" in snap.error
        assert "download_models" in snap.error  # tells the presenter what to do
        step = next(s for s in snap.loading if s.name == "pose2d")
        assert step.status == "failed"
    finally:
        engine.stop()


def test_an_unavailable_3d_lifter_does_not_stop_the_routine(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "ready":
            time.sleep(0.02)
        engine.begin_routine()
        snap = _run_to_completion(engine)
        assert snap.status == "finished"
        assert snap.pose.rig_3d is None
    finally:
        engine.stop()
```

Create `tests/webui/test_preflight.py`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from demo_check import format_rows, preflight  # noqa: E402


def test_preflight_returns_named_checks():
    names = [name for name, _, _ in preflight()]
    assert "python packages" in names
    assert "pose weights" in names
    assert "llm weights" in names
    assert "tts weights" in names
    assert "coach voice" in names
    assert "ffmpeg" in names


def test_every_row_has_a_hint_when_it_fails():
    for name, ok, hint in preflight():
        if not ok:
            assert hint, f"failing check {name} must carry a hint"


def test_format_rows_marks_pass_and_fail():
    out = format_rows([("a", True, ""), ("b", False, "do the thing")])
    assert "✅" in out and "❌" in out
    assert "do the thing" in out
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run pytest tests/engine/test_engine.py tests/webui/test_preflight.py -q`
Expected: FAIL — no `demo_check` module; the error message assertions fail.

- [ ] **Step 3: Make load failures actionable**

In `src/engine/engine.py`, add above `PipelineEngine`:

```python
class EngineStartupError(RuntimeError):
    """A stage could not start. Carries a hint the presenter can act on."""


_STARTUP_HINTS = {
    "camera": "check the camera is not in use by another app; with the `ip` "
    "source selected in the control bar, confirm the phone URL opens in a browser",
    "pose2d": "run `uv run python scripts/download_models.py` to fetch the "
    "RTMPose/YOLOX ONNX weights",
    "pose3d": "re-clone MotionBERT into vendor/motionbert (visualization only; "
    "the demo runs without it)",
    "llm": "run `uv run python scripts/download_models.py` to fetch "
    "models/qwen3_5_4b_mxfp4",
    "tts": "run `hf download mlx-community/VoxCPM2-8bit --local-dir "
    "models/voxcpm2/8bit`, or switch the Voice selector to `gemini`",
}
```

Wrap each load stage so a failure is attributed to its step. Replace the body of
`_load` calls with a helper and use it for camera / pose2d / llm / tts (pose3d
already degrades to `failed` without raising):

```python
    def _stage(self, name: str, fn):
        self._set_step(name, "loading")
        self._publish_idle()
        try:
            result = fn()
        except Exception as exc:
            self._set_step(name, "failed", str(exc))
            self._publish_idle()
            raise EngineStartupError(
                f"{name} failed to load: {exc}. Hint: {_STARTUP_HINTS[name]}"
            ) from exc
        return result
```

e.g. the pose2d stage becomes:
```python
        self._pose = self._stage("pose2d", self._deps.make_pose2d)
        self._set_step("pose2d", "ok", "RTMPose-m + YOLOX-m (CoreML)")
        self._publish_idle()
```
Apply the same shape to `camera` (the lambda must call both `make_capture` and
`start()`), `llm` and `tts`.

- [ ] **Step 4: Surface the hint in the UI**

In `src/webui/runtime.py`, replace the plain `st.error(...)` in
`render_control_bar` with:

```python
    snap = engine.snapshot() if engine is not None else None
    if snap is not None and snap.error:
        st.error(snap.error, icon="🚨")
        failed = [s for s in snap.loading if s.status == "failed"]
        if failed:
            st.caption(
                "Failed stages: "
                + ", ".join(f"**{s.name}** ({s.detail})" for s in failed)
            )
        st.caption(
            "Rehearsal fallback: stop the app and relaunch with "
            "`WORKOUT_UI_ENGINE=fake uv run python main.py`."
        )
```

- [ ] **Step 5: Write `scripts/demo_check.py`**

```python
"""Pre-demo preflight. Run this before walking on stage.

    uv run python scripts/demo_check.py

Exits non-zero if any required asset is missing, and prints exactly what to run
to fix it.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_REQUIRED_PACKAGES = ("streamlit", "plotly", "cv2", "onnxruntime", "mlx")


def _packages() -> tuple[bool, str]:
    missing = [p for p in _REQUIRED_PACKAGES if importlib.util.find_spec(p) is None]
    if missing:
        return False, f"missing {', '.join(missing)} — run `uv sync --all-extras`"
    return True, ""


def _path_check(rel: str, hint: str) -> tuple[bool, str]:
    return (ROOT / rel).exists(), hint


def preflight() -> list[tuple[str, bool, str]]:
    ok_pkgs, pkg_hint = _packages()
    rows = [("python packages", ok_pkgs, pkg_hint)]
    rows.append(
        ("pose weights", *_path_check(
            "models/rtmlib_cache",
            "run `uv run python scripts/download_models.py`",
        ))
    )
    rows.append(
        ("llm weights", *_path_check(
            "models/qwen3_5_4b_mxfp4",
            "run `uv run python scripts/download_models.py`",
        ))
    )
    rows.append(
        ("tts weights", *_path_check(
            "models/voxcpm2/8bit",
            "run `hf download mlx-community/VoxCPM2-8bit --local-dir "
            "models/voxcpm2/8bit`, or use the gemini voice",
        ))
    )
    rows.append(
        ("coach voice", *_path_check(
            "voices/coach.wav",
            "run `uv run python scripts/design_voice.py --promote <take>`",
        ))
    )
    rows.append(
        ("3d rig (optional)", *_path_check(
            "vendor/motionbert",
            "optional — re-clone MotionBERT for the 3D panel",
        ))
    )
    rows.append(
        (
            "ffmpeg",
            shutil.which("ffmpeg") is not None
            or importlib.util.find_spec("imageio_ffmpeg") is not None,
            "install ffmpeg or `uv add imageio-ffmpeg` (clips fall back to WAV)",
        )
    )
    return rows


def format_rows(rows) -> str:
    lines = []
    for name, ok, hint in rows:
        mark = "✅" if ok else "❌"
        lines.append(f"{mark}  {name}" + (f"\n     → {hint}" if not ok else ""))
    return "\n".join(lines)


REQUIRED = {"python packages", "pose weights", "llm weights"}


def main() -> int:
    rows = preflight()
    print(format_rows(rows))
    failed = [name for name, ok, _ in rows if not ok and name in REQUIRED]
    if failed:
        print(f"\nBLOCKING: {', '.join(failed)}")
        return 1
    print("\nReady to demo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Make `download_models.py` fetch the TTS weights**

`scripts/download_models.py` already has a `download_voxcpm()` (snapshot of
`mlx-community/VoxCPM2-8bit` into `models/voxcpm2/8bit`) wired into `main()`,
but the progress labels are stale (`[1/3]`, `[2/3]`, then `[3/4]`, `[4/4]`) and
`CLAUDE.md` still says VoxCPM is "Not yet in `scripts/download_models.py`". Fix
both so the preflight hints are true. If `download_voxcpm` is missing on your
checkout, add it in the file's existing style:

```python
def download_voxcpm():
    print("[4/4] Downloading VoxCPM2 Thai TTS (8-bit MLX, ~3 GB)...")
    from huggingface_hub import snapshot_download

    target_dir = MODELS_DIR / "voxcpm2" / "8bit"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id="mlx-community/VoxCPM2-8bit",
        local_dir=str(target_dir),
    )
    print(f"       VoxCPM2 at {path}")
```

and call it last in `main()`. Then relabel the four steps `[1/4]` … `[4/4]`:

```bash
sed -i '' 's/\[1\/3\]/[1\/4]/; s/\[2\/3\]/[2\/4]/' scripts/download_models.py
grep -n '\[./4\]' scripts/download_models.py   # expect exactly four lines, 1..4
```

Update the `models/voxcpm2/8bit/` bullet in `CLAUDE.md`'s "Model artifacts" to
say it is downloaded by `scripts/download_models.py`, and change the `tts` hint
in `_STARTUP_HINTS` and the `tts weights` row in `demo_check.py` to
``run `uv run python scripts/download_models.py` `` (keep the `hf download`
one-liner as the alternative).

- [ ] **Step 6b: Run the tests**

Run: `uv run pytest tests/engine tests/webui -q`
Expected: PASS.

- [ ] **Step 7: Run the preflight for real**

Run: `uv run python scripts/demo_check.py`
Expected: a table of checks. Fix anything marked BLOCKING before continuing.

- [ ] **Step 8: Write the runbook**

Create `docs/demo/2026-08-23-presentation-runbook.md`:

```markdown
# Presentation Runbook — Workout AI Stretch Coach

## 30 minutes before

1. `uv run python scripts/demo_check.py` — everything green.
2. `uv run python main.py`, press **▶ Start**, run one full 4-set routine.
   This warms the CoreML cache, the MLX kernels and the TTS voice; the second
   run is noticeably faster.
3. Volume up. The coach speaks Thai through the laptop speakers.
4. Close other camera apps (Zoom, Photo Booth) — they hold the device.
5. If using the phone camera: same Wi-Fi, IP Webcam app running, paste the URL
   into the control bar and confirm the camera panel shows the phone's view.
6. Launch once from the same terminal app you'll use on stage so macOS grants
   camera access to the `streamlit` subprocess; a first-launch permission prompt
   looks like a `camera failed` stage — approve it and press Stop/Start.
7. `ffmpeg` is optional; without it clips stay WAV and the Voice panel still
   replays them.

## The demo (about 4 minutes)

| Beat | What to say | What to point at |
|---|---|---|
| Setup | "Office-syndrome stretch coach — everything runs on this laptop, nothing leaves the machine." | Control bar |
| Start | Press ▶ Start, sit in frame | Camera panel |
| Pose | "RTMPose on the Neural Engine, 17 keypoints, ~18 ms a frame." | Pose panel + latency badge |
| 3D | "MotionBERT lifts a 3D rig — we keep it for visualization; the angles come from the 2D keypoints because the 3D lift is unreliable for seated desk framing." | 3D panel |
| Angles | "The rule base measures head tilt against your own calibrated neutral, with a tolerance band." Tilt out of the band deliberately. | Gauge going amber |
| LLM | "A 4B Qwen writes the coaching line in Thai, on-device." Open the prompt expander. | LLM panel |
| Voice | "VoxCPM2 speaks it — same voice every time, cloned from one designed clip." | Voice panel + clip list |
| Timeline | "And this is the whole routine — every cue, every coaching line, pinned where it happened." | Timeline strip |
| Log | Switch pages. "Everything is recorded and replayable." | Log page |

## Fallback ladder

1. Camera fails → switch the source selector to `ip` and use the phone.
2. A model fails to load → the error banner names the stage and the fix.
3. Everything fails → quit and relaunch with
   `WORKOUT_UI_ENGINE=fake uv run python main.py`. The dashboard behaves
   identically with synthetic data; say so plainly rather than pretending.
4. No network needed at any point — VoxCPM2 and Qwen are local. Only the
   `gemini` voice option needs the internet.

## Known limits to state honestly

- Only the neck stretch is scored end to end; the other five exercises are in the
  picker but disabled.
- The 25-second hold is wall-clock — the timer does not pause when form drifts;
  drift lowers the score instead.
- The 3D rig is visualization only.
```

- [ ] **Step 9: Final full verification**

Run:
```bash
uv run pytest -q
uv run ruff check
uv run python scripts/demo_check.py
```
Expected: all tests pass (including smoke tests if the weights are present), lint
clean, preflight green.

Then fix the test-count bookkeeping — this is the only place it is done.
`CLAUDE.md`'s "169" was already stale before this plan (262 collected on
2026-08-23; the deletions in Tasks 1, 2 and 15 remove 52, so expect ~210 plus
whatever `tests/engine` and `tests/webui` added):

```bash
uv run pytest --collect-only -q | tail -1          # "N tests collected"
for d in tests/pipeline tests/office_syndrome tests/engine tests/webui; do
  printf '%s: ' "$d"; uv run pytest --collect-only -q "$d" | tail -1
done
```

Put the total into `CLAUDE.md` (the `uv run pytest` comment and the
"**N total**" sentence in Testing notes) and the per-section numbers into
`tests/README.md`.

- [ ] **Step 10: Commit**

```bash
uv run ruff format
git add -A
git commit -m "feat: demo preflight, actionable startup errors, presentation runbook"
```

---

## Self-Review

**Spec coverage**

| Spec requirement | Task |
|---|---|
| §5.2.1 Camera input, webcam + IP cam | 8 (engine), 10 (source selector), 11 (panel) |
| §5.2.2 Pose estimation → COCO-17 rig | 7 (overlay), 8 (engine), 11 (panel) |
| §5.2.2 3D rig, visualization-only, in the web | 8 (lift), 11 (plotly panel + caption) |
| §5.2.2 Per-keypoint confidence of the five gating joints (nose, ears, shoulders) | 11 (confidence strip under the pose panel) |
| §5.2.3 Angles + rule-based scoring | 8 (measure/score), 12 (gauge, violations, budget) |
| §5.2.4 Local LLM text suggestion | 8 (`_TimedLLM`, prompt capture), 12 (panel) |
| §5.2.4 LLM submit / result counters (dropped-stale visibility) | 12 (counter badges on the LLM panel) |
| §5.2.5 Voice model + replayable MP3 list | 6 (archive), 8 (`on_clip`), 12 (panel), 14 (Log archive) |
| §5.2.6 Overall timeline with events | 4 (plan/merge), 13 (panel) |
| §5.1 Left rail Home/Log + minimize button | 10 |
| §5.3 Log page | 14 |
| §6 Session artifacts | 6 (layout), 8 (writing), 14 (replay + downloads) |
| §7 Remove research/, StudentPose2D | 1 |
| §7 Remove squat mode | 2 |
| §7 Remove the OpenCV app | 15 |
| §2.6 One command, graceful degradation, rehearsal without hardware | 9 (FakeEngine), 15 (`main.py`), 16 (preflight, hints, runbook) |
| §8 Risks: sidebar CSS drift, load time, camera failure | 10 Step 12 (manual verify), 16 (hints + fallback ladder) |

Only-neck-stretch scope is enforced by `EngineConfig.validate()` (Task 8) and
made visible by the picker's "coming soon" caption (Task 10).

**Deliberate spec deviations**

- Exercise picker: the five unscored exercises are listed under a "coming soon"
  caption rather than as disabled `selectbox` options — Streamlit has no
  per-option disable, and a greyed-out control reads as broken on stage.
- Planned timeline t0 is the first countdown, not Start: positioning /
  calibration has no fixed duration, so it is shown as a pre-t0 pill instead of
  a planned band, and the actual events still land at their true offsets.
- `FakeEngine` skips positioning/calibration and goes SETUP → COUNTDOWN; the
  rehearsal needs the panels populated, not a faithful wait.

**"Every task ends green" check:** the two tests that would otherwise break a
task boundary are handled explicitly — `tests/squat/test_worker.py` (exercises
`LLMWorker` with a `RepAnalysis` payload) is moved/rewritten against
`HoldAnalysis` in Task 2 before `tests/squat/` is removed, and
`tests/office_syndrome/test_screens.py` (`from screens import …`) is deleted in
Task 15 Step 5 in the same commit as `src/screens.py`.

**Placeholder scan:** every code step carries runnable code; every test step
carries the actual assertions; no "similar to Task N", no "add error handling".
The two steps that are deliberately manual (Task 10 Step 12's CSS verification,
Task 15 Step 10's real-hardware run) say exactly what to look at and what to do
if it fails.

**Type consistency check**

- `EngineHandle` methods used by the UI — `snapshot`, `events_since`, `metrics`,
  `session`, `timeline`, `clips`, `begin_routine`, `stop` — are implemented by
  both `PipelineEngine` (Task 8) and `FakeEngine` (Task 9).
- `AudioClip` fields (`clip_id, kind, text, path, ts, duration_s, fmt`) are
  identical in Task 6's dataclass, Task 12's `clip_label`, and Task 14's Log rows.
- `TimelineEntry.key/kind/label_th/label_en/offset_s/duration_s/set_index/side`
  are produced in Task 4 and consumed unchanged in Task 13.
- `MetricRow` fields (Task 5) match `metrics_frame`'s record keys (Task 14) and
  the `to_csv` header order.
- `LoadStep.status` values (`pending/loading/ok/failed/skipped`) all have entries
  in `format._STATUS_PILL` (Task 10).
- `ScoringStage.live_components` keys (`duration/precision/stability`) match
  `score_rows`' `_BUDGET` keys (Task 12) and `rules_hold.score_hold`'s output.
- `TTSWorker(tts, on_clip=None, player=None)` (Task 8) is called with keywords
  everywhere; the existing positional call in `src/app.py` stays valid until
  Task 15 deletes that file.
- `LLMWorker.submit(payload, **kwargs)` keeps its signature through Task 2; the
  surviving `test_worker.py` cases use `HoldAnalysis` / `LiveSnapshot`
  payloads with `exercise=`, matching what `PipelineEngine` submits in Task 8.
- `FakeEngine(config, clock, runs_dir)` (Task 9) is the single source of truth
  for the engine constructor shape; Task 10's `runtime.py` builds both
  `FakeEngine` and `PipelineEngine` through that same positional triple, so a
  signature change must be made in Task 9 first.
- `tests/office_syndrome/test_screens.py` is the only test importing `screens`;
  no `tests/engine` or `tests/webui` test touches `screens`, `render`,
  `selector` or `app`, which is what lets Task 15 delete them without a port.

## Execution Handoff

Recommended split for parallel work: Tasks 1-9 are engine-side and can be done by
one worker straight through; Tasks 10-14 are UI-side and depend only on Task 9's
`FakeEngine`, so they can start as soon as it lands. Tasks 15-16 must come last.
