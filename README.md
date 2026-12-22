# Workout AI — Real-Time Form Coach (Thai)

Real-time webcam-based form coach for macOS Apple Silicon. The entry point is a Streamlit dashboard (`main.py` → `src/webui/app.py`) driving a guided neck-stretch routine: four alternating 25-second holds (left, right, left, right) with live Thai coaching and spoken cues. Joint angles are measured **directly from 2D keypoints** (nose / ears / shoulders) — robust to the seated, desk-camera framing where the 3D lift fails (see `CLAUDE.md` → "2D-direct measurement"); the 3D rig on screen is visualization-only.

## Setup

```bash
uv sync --all-extras
uv run python scripts/download_models.py     # ~6 GB, one-time
```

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

### Use a phone as the camera (IP Webcam over LAN)

Install the **IP Webcam** Android app, start its server, and note the URL it shows (e.g. `http://192.168.1.104:8080`). Then, from a machine on the same network:

```bash
uv run python -m camera --url http://192.168.1.104:8080/video                 # preview the stream first (q/Esc to quit)
uv run python main.py                                                         # ip source + URL are chosen in the control bar
```

Frames are letterboxed to the app's working size, so pose angles stay correct regardless of the phone's resolution. There is no `--source` flag on `main.py` anymore — only `python -m camera` still takes `--url`.

Diagnostic / debugging:

```bash
uv run python scripts/profile_pipeline.py                                     # headless per-stage timing (CPU%, ms/stage)
```

## Development

```bash
uv run pytest                       # full test suite
uv run pytest -k "not smoke"        # skip tests that load heavy model weights
uv run pytest tests/office_syndrome # one section (pipeline / office_syndrome / engine / webui)
uv run ruff check                   # lint
uv run ruff format                  # format
```

## Stack

| Layer | Model | Framework |
|---|---|---|
| 2D pose | YOLOX-m + RTMPose-m (balanced; default) | rtmlib (ONNX) on **CoreML / Neural Engine** |
| 3D lift (visualization only) | MotionBERT-Lite | PyTorch on MPS |
| Form analysis | **2D-direct** joint angles + per-user calibration + camera-view gating + phase FSM | pure Python |
| Thai feedback | Qwen3.5-9B via the machine-local `local-mtp` endpoint (mtplx, OpenAI-compatible, port 8001) | HTTP client (`feedback/llm.py`); no LLM weights in this repo |

The 2D model defaults to the balanced tier on the Neural Engine (54 fps; far more accurate keypoints than the old lightweight+CPU path). CPU stays cool — ONNX threads are pinned to 2 and inference is throttled to ~15 Hz. See `docs/perf/2026-05-23-coreml-experiment.md`.

## Acceptance criteria

Shared pipeline:

- [x] Skeleton overlay ≥ 25 FPS on M-series (balanced + CoreML ≈ 54 fps; full per-frame infer+lift ≈ 23 ms).
- [x] 3D rig updates at ≥ 5 Hz (6 Hz in the pipeline engine).
- [x] Models live in `./models/` and load from disk on subsequent runs.

### Neck-stretch routine (current launcher mode)

- [x] Guided four-set routine (left, right, left, right) driven by `RoutineFSM` (SETUP → POSITIONING → COUNTDOWN → HOLD → TRANSITION → SUMMARY).
- [x] 3-second positioning + calibration window captures the user's neutral posture; targets scored as a delta from neutral.
- [x] Spoken Thai cues at each transition (on-device VoxCPM2 by default, `GeminiTTS` optional, macOS `say -v Kanya` as the last-resort fallback).
- [x] Each set is a fixed 25 s wall-clock hold; the engine accumulates in-target time and counts drift edges directly per frame (`score_frame` + `score_hold`), with a stability penalty on drift count. The timer does **not** pause when form drifts. (`HoldFSM`'s `IDLE / ENTERING / HOLDING / DRIFTED / COMPLETE` lifecycle, with pause-on-drift timing, is preserved infrastructure — not driven by this routine.)
- [x] 100-pt score per set (50 duration / 30 precision / 20 stability) + Thai summary from the local Qwen endpoint.
- [x] Live Thai nudges during the hold (first at 4 s, then every 5.5 s; rule-chosen content, reworded by the 9B endpoint).
- [x] Coach language: Thai or English, for the voice, the coaching text and the phone's screen (dashboard panel labels are not translated). Pick it with "Coach voice" on the dashboard or the ไทย / English switch in the phone app; it can be changed at any time and both stay in step.
- [x] **2D-direct measurement** (nose+shoulders), robust to seated/desk-camera framing where the 3D lift is structurally invalid.
- [x] **Camera-view gating** — exercise declares `valid_views`; an out-of-view frame simply isn't scored (no in-target time accrues) and the pose panel shows a "rotate to face the camera" badge, rather than pausing an FSM state.

Design specs:

- [Streamlit demo dashboard](docs/superpowers/specs/2026-08-23-streamlit-demo-dashboard-design.md) — current entry point.
- [Office syndrome stretches](docs/superpowers/specs/2026-05-22-office-syndrome-stretches-design.md) — current launcher mode.
- [3D scoring upgrade](docs/superpowers/specs/2026-05-19-3d-scoring-design.md) — historical; superseded for stretches by the 2D-direct decision (kept for the parked squat path).
- [Original squat coach](docs/superpowers/specs/2026-05-18-pose-form-coach-design.md) — historical; squat mode is parked, not wired to the entry point.
