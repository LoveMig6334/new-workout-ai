# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Real-time webcam-based form coach for macOS Apple Silicon. The entry point is a
**Streamlit dashboard** (`main.py` → `src/webui/app.py`): the whole pipeline runs
headless on a daemon thread inside `PipelineEngine` (`src/engine/engine.py`), and
the dashboard is a read-only consumer that polls it. Per frame the pipeline runs
2D pose → **2D-direct angle measurement** → rule-based form analysis, and
produces Thai-language coaching feedback from the machine-local **`local-mtp`**
Qwen3.5-9B endpoint (an OpenAI-compatible mtplx server on port 8001, served
from the sibling `local_mtp_agent` checkout — no LLM weights live in this repo). The 3D lift
(MotionBERT-Lite) is **off in the demo** (`EngineConfig.enable_3d=False`): it
was visualization-only and unreliable for seated framing — see "2D-direct
measurement" below — so step 3 of the dashboard now plots the 2D COCO-17
skeleton from step 2 instead (`webui/components/skeleton2d.py`). The
`Pose3D` code path is kept behind `enable_3d=True` for experiments.

There is one exercise mode: the guided neck-stretch routine. `PipelineEngine`
loads pose + TTS once and connects to the LLM endpoint, then drives the routine with `RoutineFSM`
(`src/routine.py`): SETUP (dashboard's ▶ Start button) → POSITIONING (3s
clean-frame window doubles as calibration) → COUNTDOWN (3·2·1 + spoken side cue)
→ HOLD (fixed 25s wall-clock; form measured per frame via 2D-direct tilt +
`score_frame`) → TRANSITION → repeat for 4 alternating sides (left, right, left,
right) → SUMMARY. Per-set scoring reuses `rules_hold.py` (`frame_multiplier` +
`score_frame` per frame, a `HoldAccumulator` per set, `score_hold` at set end) +
`NeckStretchLeft`/`NeckStretchRight` exercise data — the set score is 100× the
time-weighted mean **smoothstep multiplier** (see "Phase detection and scoring");
the engine also accumulates in-target time and counts drift edges (informational) rather than
driving `HoldFSM` (the fixed-wall-clock set makes its IDLE→…→COMPLETE lifecycle
unnecessary). Audio is spoken Thai via `feedback/voxcpm_tts.py` (`VoxCPMTTS`,
on-device VoxCPM2 — the default; `GeminiTTS` via the dashboard's Voice picker;
macOS `say` as the last-resort fallback for both), played by `TTSWorker`. The
on-screen skeleton is the 2D COCO-17 plot in `webui/components/skeleton2d.py`. Design
spec: `docs/superpowers/specs/2026-05-23-neck-stretch-realtime-demo-design.md`;
plan: `docs/superpowers/plans/2026-05-23-neck-stretch-realtime-demo.md`. The
dashboard cutover itself is specced in
`docs/superpowers/specs/2026-08-23-streamlit-demo-dashboard-design.md` (impl
plan: `docs/superpowers/plans/2026-08-23-streamlit-demo-dashboard.md`).

Weights (RTMPose, VoxCPM, MotionBERT when enabled) are loaded once by
`PipelineEngine` and reused across all sets and routine loops; the LLM is a
separate process (`local-mtp 9b`) that stays up between launches. Spec for the office-syndrome stretch
architecture: `docs/superpowers/specs/2026-05-22-office-syndrome-stretches-design.md`.

## Commands

This project uses `uv` (Python 3.12) — always invoke Python via `uv run`.

```bash
uv sync --all-extras                          # install + dev deps
uv run python scripts/download_models.py      # one-time, ~3.5 GB into ./models/ (pose + MotionBERT + VoxCPM; the LLM is NOT downloaded — see local-mtp)
uv run python main.py                         # runs `local-mtp start 9b` (idempotent) then launches Streamlit: dashboard at http://localhost:8501 — pick webcam/ip/phone, ▶ Start, 4x25s alternating holds with spoken Thai cues → summary
uv run streamlit run src/webui/app.py         # equivalent to `uv run python main.py` without the launcher; the engine still starts the LLM endpoint itself via `feedback.llm.ensure_server`
local-mtp 9b                                  # start the Thai-coach LLM endpoint by hand (Qwen3.5-9B, http://127.0.0.1:8001/v1); `local-mtp status` / `local-mtp logs 9b` / `local-mtp stop 9b`
WORKOUT_LLM_AUTOSTART=0 uv run python main.py # never spawn local-mtp (the endpoint must already be up); WORKOUT_LLM_URL / WORKOUT_LLM_MODEL / WORKOUT_LLM_MODEL_KEY override the endpoint
WORKOUT_UI_ENGINE=fake uv run python main.py  # rehearse the dashboard with FakeEngine — no camera, no models
uv run python -m camera --url http://<phone-ip>:8080/video --rotate 270  # standalone IP webcam preview (verify the phone stream first; a portrait phone needs --rotate 270)
uv run python -m mobile --token demo          # Android thin-client gateway preview (no models): prints the Wi-Fi pair URL + QR and the USB (`adb reverse tcp:8765 tcp:8765`) URL, shows upright frames + link stats; --no-window --snapshot f.jpg for headless
uv run python scripts/phone_sim.py "ws://127.0.0.1:8765/v1/stream?token=demo" --rotate 90   # Python stand-in for the Android app (protocol v1); --source webcam|video, --control start

# Android thin client (android/, Kotlin + Compose + CameraX + OkHttp; toolchain: Android Studio's JBR = JAVA_HOME, SDK at ~/Library/Android/sdk)
cd android && ./gradlew assembleDebug testDebugUnitTest   # APK at app/build/outputs/apk/debug/app-debug.apk; JVM tests incl. the shared golden header (never pipe ./gradlew output — the daemon holds the pipe; redirect to a file)
adb install -r android/app/build/outputs/apk/debug/app-debug.apk && adb reverse tcp:8765 tcp:8765
adb shell am start -n ai.klaisen.client/.MainActivity --es pair_url "ws://127.0.0.1:8765/v1/stream?token=<32 hex>"   # scripted connect (needs camera permission: adb shell pm grant ai.klaisen.client android.permission.CAMERA)

uv run python scripts/bench_voxcpm.py         # TTS throughput on the demo's real Thai phrases (x-realtime + time-to-first-audio)
uv run python scripts/design_voice.py         # audition energetic Thai coach voices -> voices/auditions/*.wav
uv run python scripts/design_voice.py --promote bright_female_coach_take2   # freeze the winner as voices/coach.wav

uv run python scripts/profile_pipeline.py     # headless per-stage timing harness (CPU%, ms/stage); flags: --onnx-threads, --pose-stride, --output
uv run python scripts/demo_check.py           # end-to-end smoke check of the dashboard entry point (Task 16)
uv run python scripts/phone_e2e_check.py      # REAL pipeline fed by the phone simulator: ▶ from the phone, kill it mid-hold (expect auto-pause), reconnect + resume, 4 sets, then disconnect (expect the pairing screen) and pair again; prints fps / pose ms / decode ms (docs/perf/2026-11-14-phone-stream.md)

uv run pytest                                 # run full test suite (685)
uv run pytest tests/office_syndrome           # single section (pipeline / office_syndrome / engine / webui / mobile)
uv run pytest tests/pipeline/test_angles.py   # single file
uv run pytest -k "not smoke"                  # skip everything that loads heavy weights or needs the local-mtp endpoint
uv run ruff check                             # lint
uv run ruff format                            # format
```

`pytest.ini_options` sets `pythonpath = ["src"]`, so tests import as `from analysis.* import ...`, `from feedback.* import ...`, `from engine.* import ...`, etc. without an editable install.

## Architecture

Two layers. `src/engine/engine.py::PipelineEngine` owns the whole pipeline —
camera, models, `RoutineFSM`, scoring accumulation, the LLM worker and the TTS
worker — running on its own daemon thread; it never touches Streamlit. `src/webui/`
is a read-only consumer: `main.py` launches `streamlit run src/webui/app.py`,
which builds (or reuses, via `st.cache_resource`) a `PipelineEngine` and polls it
from `st.fragment`-decorated panels on independent timers (camera 1/30 s,
pose 1/15 s, scoring 0.25 s, LLM/voice 2 s, timeline 1.5 s, the Log page's event stream 1 s — a measured rerun budget, see the dashboard spec and `docs/perf/2026-08-30-streamlit-gc-stall.md`; every rerun must NOT trigger Streamlit's default post-run `gc.collect(2)` — see `docs/perf/2026-08-30-streamlit-gc-stall.md`) — see `src/webui/pages/`
and `src/webui/components/`. The Home page is the **KlaiSen V2.1 — Demo WebUI**
single-screen layout: a 3-column grid of the five pipeline steps (1 camera / 2
pose · 3 2D skeleton / 4 angle measurement · 5 local LLM + voice) with the **routine
timeline tracker** underneath as a separate strip whose ▶ Play / ⏸ Pause button
drives the real routine (`engine.begin_routine()` / `pause()` / `resume()` — the
engine runs the FSM on a *routine clock* that freezes while paused; camera/pose
keep streaming). The sidebar (`webui/nav.py`) carries the brand, Home / Log, a
⚙ Setting expander (video panels 1–2 height + column width, chart panels 3–4 height, timeline height, show/hide timeline — all
`session_state` keys with defaults in `nav.SETTINGS_DEFAULTS`) and Minimize;
Streamlit's own sidebar is drag-resizable. `webui/theme.py::page_css` is the CSS
that makes the grid fit one screen (hides Streamlit's header and the
auto-generated multipage nav that a `pages/` dir beside `app.py` would otherwise
list, caps stage images at `panel_h`). The engine publishes three things the UI reads under
a lock: an immutable `EngineSnapshot` (`engine/state.py` — one sub-dataclass per
stage: `CameraStage`, `PoseStage`, `ScoringStage`, `LLMStage`, `VoiceStage`,
`RoutineStage`; frames cross as pre-encoded JPEG bytes so the UI never imports
OpenCV), an append-only `EventLog` (`engine/events.py`, sequence-numbered so the
UI can poll `events_since(seq)`), and a `MetricSeries` (`engine/state.py`, a
bounded ring buffer feeding the Log page's angle-history chart and
`metrics.csv`). `EngineConfig` is built from the dashboard's control-bar
widgets (source `webcam`/`ip`/`phone`, IP url, TTS engine, exercise). With
`source="phone"` the camera panel shows a pairing QR until the KlaiSen Android
app connects, and `webui/runtime.get_engine` attaches the mobile gateway
(`src/mobile/`) to the engine so the phone receives routine state and its ▶/⏸
drive `begin_routine()`/`pause()`/`resume()`. Setting `WORKOUT_UI_ENGINE=fake`
swaps in `engine/fake.py::FakeEngine` — the same public surface, no weights, no
camera — for UI tests and rehearsal.

### Neck-stretch demo flow (current entry point)

`PipelineEngine._load()` loads pose + TTS weights once and connects to the
`local-mtp` LLM endpoint (starting it if needed), publishing a `LoadStep` per
stage so the dashboard can show progress, then `_loop()` runs the
routine, driven by the pure `RoutineFSM` (`src/routine.py`): SETUP (dashboard's
▶ Start button) → POSITIONING (the 3s clean-frame window doubles as calibration)
→ COUNTDOWN (3·2·1 + side cue) → HOLD (fixed 25s wall-clock; form measured per
frame via the 2D-direct tilt + `score_frame`) → TRANSITION → repeat for 4
alternating sides → SUMMARY. Audio is spoken Thai via `feedback/voxcpm_tts.py`
(`VoxCPMTTS` on-device VoxCPM2 by default, `GeminiTTS` via the dashboard's Voice
picker, macOS `say` as the shared last-resort fallback), played by `TTSWorker`.
Step 3 of the dashboard is the 2D COCO-17 skeleton (`webui/components/skeleton2d.py`,
plotted from `PoseStage.keypoints` / `scores`, mirrored to match the camera);
the MotionBERT rig is disabled (`enable_3d=False`, load step reports `skipped ·
2D-only demo`) and `PoseStage.rig_3d` stays `None`.

**TTS voice stability.** VoxCPM2 voice design re-samples a *new* voice on every
call, so it is never used at runtime. `scripts/design_voice.py` auditions
candidate descriptions offline, the winner is promoted to `voices/coach.wav`, and
`VoxCPMTTS` clones from that fixed clip (`ref_audio`) on every utterance. Weights
are `models/voxcpm2/8bit` (`mlx-community/VoxCPM2-8bit`, MLX).

**Cue clip cache.** The fixed phrases (`engine.CUE_PHRASES`: 3·2·1, get-ready /
step-back, side cues, done, face-camera, plus the coach's standard lines from
`_standard_lines()`) are synthesized by `TTSWorker.precache()` at
startup and persisted to `EngineConfig.tts_cue_cache_dir`
(`models/tts_cue_cache/`, gitignored) as `<sha1(cache_id + text)>.wav`. The
key is the synthesizer's `cache_id` (VoxCPM: model path + `voices/coach.wav`
size/mtime + timesteps + cfg; Gemini: model + voice; `say` fallback), so a
re-promoted coach voice or a different engine misses naturally. Measured: the
TTS load stage goes from ~9.4 s (cold, every cue synthesized) to ~1.7 s (warm —
model load + one warm-up utterance). The dashboard's loading panel shows
`voxcpm · 38/38 cues from cache` (Thai + English); delete the directory to force re-synthesis. Measured ~2.5x
realtime at the default 10 timesteps on an M5 Max — see
`docs/perf/2026-08-09-voxcpm2-tts.md`. Note `mlx-audio` must be ≥ 0.4.7; 0.4.3
ships VoxCPM v1 only and has no `voxcpm2` backend.

Data flow per frame (hold mode — used within each set of the routine), all inside
`PipelineEngine._loop`:

```
── session start: POSITIONING samples → calibrate_from_samples → BaselinePose (user's own neutral pose)
WebcamCapture (bg thread)
   → Pose2D (YOLOX-m + RTMPose-m via rtmlib/ONNX on CoreML/ANE)  kps:(17,2) + scores
       (2D inference gated on a NEW camera frame via cap.read_latest_with_ts —
        the loop runs faster than the camera, so duplicate frames reuse the last
        kps/scores instead of re-inferring; the engine loop is capped at ~30 fps)
   → classify_view(kps, scores) → view gate: if view ∉ exercise.target.valid_views,
                                   skip scoring + show "rotate" coaching
   → exercise.measure(PoseFrame, baseline)                 {joint_name: degrees}
       (2D-DIRECT: e.g. head_lateral_tilt_2d from nose+shoulders; baseline-subtracted)
       → rules_hold.frame_multiplier(target, measured)     (smoothstep ×0..1, NaN = unmeasured)
           → HoldAccumulator.add(dt, multiplier)          (time-weighted mean after the grace period = the score)
       → rules_hold.score_frame(target, measured)          (in_target: bool, violations)
           → in_target_ms / drift_count / worst severity (informational: UI, coach hints)
   → (visualization only) coco17_to_h36m17 → Pose3DBuffer (27-frame) → Pose3D
                                   (MotionBERT-Lite, MPS) → rig for the 3D panel
   → live (first at 4 s, then every 5.5 s): LLMWorker.submit(LiveSnapshot, exercise=...)
   → on COMPLETE: rules_hold.score_hold(...) → LLMWorker.submit(HoldAnalysis, exercise=...)
                  → ThaiCoachLLM.generate(payload, exercise=...) — dispatches on payload type,
                    POSTs /v1/chat/completions to the local-mtp endpoint (enable_thinking=false)
   → engine._publish(...) → EngineSnapshot (under lock) + EventLog.append(...)
                  → polled by st.fragment panels in src/webui/
```

**2D-direct measurement (why the 3D lift is visualization-only).** MotionBERT-Lite is finetuned on Human3.6M (full-body standing/walking) and produces structurally invalid output (crossed ankles, 2-3× elongated bones) for the seated / upper-body-only / desk-camera framing this project targets — confirmed even on clean ≥0.79-confidence inputs. No off-the-shelf 2D→3D lifter fixes this (the whole field finetunes on H36M). So measurements are computed **directly from 2D COCO keypoints** in `analysis/angles.py` (`head_lateral_tilt_2d` + the cookbook below), which only need nose/ears/shoulders — reliable in a desk frame. The 3D lift is now disabled in the demo (`enable_3d=False`); flip it on only for experiments — the dashboard no longer renders it.

### Coordinate systems & keypoint layouts

- **2D keypoints throughout `analysis/`**: COCO-17 indices (see `analysis/angles.py` for the canonical index constants). Image-pixel coords with y growing downward — that's why `hip_below_knee` checks `hip_y > knee_y`.
- **3D keypoints**: Human3.6M-17 layout. `pose3d.coco17_to_h36m17` synthesizes pelvis, spine, and thorax from COCO joints (indices marked `-1`, `-2`, `-3` in `COCO_TO_H36M`). Normalization in `_normalize_2d` divides both x and y by frame **width** (not height) — this matches MotionBERT's expected input convention; do not "fix" it.
- **Heatmaps for attention overlay**: reconstructed from RTMPose's simcc outputs via outer product (see `pose2d.infer_with_heatmaps`). This is a monkey-patch of `rtmlib`'s pose estimator; if `rtmlib` API shifts, the patch silently degrades and `heatmaps` becomes `None`.

### Phase detection and scoring

Two FSMs live in `analysis/phases.py`. They share no state and aren't polymorphic — pick the right one for the exercise shape.

**`HoldFSM` (timed-hold stretches — preserved infrastructure; NOT used by the current neck-stretch routine, which uses fixed-wall-clock sets and counts in-target time / drift edges directly in `PipelineEngine._loop`).** Takes a single `bool in_target` per frame (computed upstream by `rules_hold.score_frame`) and tracks the lifecycle `IDLE → ENTERING → HOLDING → COMPLETE`, with a `DRIFTED` branch off `HOLDING`. Two parameters with defaults: `stability_window_s=0.5` (gate to filter accidental fly-throughs), `drift_grace_s=0.3` (forgive single-frame jitter). Pause-on-drift semantics — `in_target_ms` advances only while `HOLDING`. Drift past grace transitions back to `ENTERING` (preserving accumulated `in_target_ms` per spec §5.2) and increments `drift_count`, which feeds the stability score. Fires `on_hold_complete(meta)` with `in_target_ms` / `drift_count` / `completed_ts`.

`analysis/rules_hold.py` is the generic, exercise-agnostic scorer:
- `score_frame(target, measured) -> (in_target, violations)`: per-frame predicate driving the FSM. NaN or missing measurement → out-of-target with severity 1.0. Deviation past tolerance ramps severity from 0 at the edge to 1.0 at 2× tolerance.
- `smoothstep_multiplier(error, dead_zone, max_error)`: the **one scoring curve** — ×1.0 for |error| ≤ dead zone, then `1 − (3x² − 2x³)` with `x = (|e| − dead_zone)/(max_error − dead_zone)`, exactly ×0.0 at |error| ≥ max error. Bounds are per joint on `JointTarget` (`dead_zone_deg` / `max_error_deg`, defaulting to 0.5× / 2.5× the tolerance); the neck stretch uses 5° / 25° (×0.84 at 10° off, ×0.5 at 15°, ×0.16 at 20°). `frame_multiplier(target, measured)` averages it over the target's joints; NaN/missing joint → NaN (unmeasured, not wrong).
- `HoldAccumulator`: time-weighted mean of the multiplier over one hold. Scoring starts at the first frame with multiplier ≥ 0.5 or after `grace_s=3` s, whichever comes first (moving into the stretch after the start cue isn't penalised); NaN frames widen the window but not the mean and lower `valid_ratio`.
- `score_hold(exercise_name, target, acc, in_target_ms, drift_count, max_severity_seen) -> HoldAnalysis`: `score = round(100 × acc.mean)`; `measurable=False` when `valid_ratio < MIN_VALID_RATIO` (0.7). `in_target_ms`, `drift_count` and the worst severities (collected only after the grace period) are carried as observations for the coach/UI and do **not** change the score. The session score (`engine._aggregate`) is the mean of the set scores. Replaced the old 50 duration / 30 precision / 20 stability rubric (2026-11-24): its precision term took the single worst frame, so the move-into-pose frames zeroed it in almost every set.

Per-exercise data lives under `src/exercises/`. Each module declares `name`, `display_th`, `target: TargetPose` (joint angle ranges + tolerances + Thai hints + `valid_views`), `prompt: PromptTemplate` (Thai live + summary templates), and a `measure(frame, baseline=None) -> dict[str, float]` method. `measure` reads **2D keypoints** (`frame.keypoints_2d` + `frame.scores`) and, when a `BaselinePose` is passed, returns the angle **relative to the user's neutral** rather than absolute. Add a new exercise: drop a new module in, register it in `exercises/__init__.py::EXERCISES`.

### Calibration, camera-view gating, and the 2D measurement cookbook

- **`src/calibration.py`** — `PipelineEngine._loop` appends a keypoint/score pair to `calib_samples` on every clean frame while `RoutineFSM` is in POSITIONING, then builds a `BaselinePose` (neutral shoulder width, head-lateral-tilt, shoulder-y asymmetry) once positioning completes. Targets like `NeckStretchLeft`'s `-35°` are then interpreted as a delta from the user's own neutral, which absorbs camera distance / sitting height / habitual posture. `calibrate_from_samples(samples, min_clean_frames)` is the pure, testable core; it raises `CalibrationError` if too few clean frames arrive (the engine falls back to a zero baseline = absolute-angle mode).
- **`src/analysis/camera_view.py`** — `classify_view(kps, scores) -> CameraView` (FRONT / THREE_QUARTER / SIDE / UNKNOWN), keyed off shoulder-width-to-Δy ratio + ear visibility. Each `TargetPose` declares `valid_views`; when the live view falls outside that set `PipelineEngine._loop` skips scoring for the frame, emits a `VIEW_INVALID` event, and (after a few seconds out of view) plays a Thai "หันหน้าเข้ากล้อง" cue. `NeckStretchLeft` allows `(FRONT, THREE_QUARTER)` — side view collapses the shoulder lateral reference.
- **2D cookbook in `analysis/angles.py`** — each is a pure `(kps_2d, scores, ...) -> float`, NaN-gated on the keypoints it reads, normalized by a body-frame scalar (shoulder width / forearm length) or computed inside an `atan2` where magnitude cancels: `head_lateral_tilt_2d`, `craniovertebral_angle_2d` (forward-head/CVA), `forward_head_offset_normalized_2d`, `neck_flexion_2d`, `shoulder_elevation_asymmetry_2d`, `shoulder_protraction_ratio_2d`, `wrist_extension_2d`. These cover the remaining office-syndrome exercises without touching the 3D path. `head_lateral_tilt_2d` is mirror-invariant (keys off the body's own shoulder vector), so display mirroring doesn't change the sign convention.

### LLM feedback

`feedback/llm.py::ThaiCoachLLM` is an HTTP client for the machine-local **`local-mtp`** endpoint: `~/.local/bin/local-mtp` (from the sibling `local_mtp_agent` checkout) serves **Qwen3.5-9B** through mtplx as an OpenAI-compatible server at `http://127.0.0.1:8001/v1` (model id `qwen3.5-9b-mtplx-speed`). Nothing LLM-related is loaded in this process and no LLM weights live under `models/`. Constructing `ThaiCoachLLM()` calls `ensure_server()`: probe `GET /v1/models`; if it doesn't answer, run `local-mtp start 9b` (idempotent) and poll until it does (a cold 9B start takes ~5 s; timeout 180 s). `main.py` runs the same `local-mtp start 9b` before launching Streamlit so the load overlaps startup — the engine call is the guarantee, the launcher is the head start. **Every request sends `enable_thinking: false`** — the server runs Qwen with `--reasoning auto`, and a thinking turn spends the whole `max_tokens` budget on `reasoning_content` and returns an empty phrase (measured 160/160 reasoning tokens, `finish_reason=length`); with it off the live nudge is ~0.6 s, the set summary ~0.7 s. `<think>` blocks are still stripped defensively. Env overrides: `WORKOUT_LLM_URL`, `WORKOUT_LLM_MODEL`, `WORKOUT_LLM_MODEL_KEY` (e.g. `27b` on port 8000), `WORKOUT_LLM_AUTOSTART=0`, `WORKOUT_LOCAL_MTP` (path to the script). If the exclusive 125B `flash` model is resident, `local-mtp 9b` refuses to start and the LLM load step shows local-mtp's own message — `local-mtp stop flash` first. `PipelineEngine._load()` calls `warmup()` (one short request: proves connectivity, primes mtplx's prefix cache with the shared system prompt) before starting the LLM worker; preserve that order. `generate(payload, ..., exercise=None)` dispatches on payload type:
- `HoldAnalysis` → hold system prompt + `build_hold_summary_prompt(payload, exercise)` — `exercise=` is **required**, else `ValueError`.
- `LiveSnapshot` → hold system prompt + `build_live_prompt(payload, exercise)` — `exercise=` is **required**, else `ValueError`.

`feedback/worker.py::LLMWorker` runs in a background thread with **drop-stale** semantics: `submit(payload, **kwargs)` replaces any pending submission that hasn't been processed yet. There is no queue. Kwargs (including `exercise=`) are stored alongside the payload and forwarded to `generate()`. If submissions arrive faster than the LLM, older ones are silently dropped — by design, since stale feedback is worse than no feedback.

**What the coach may say (`feedback/coach_rules.py`).** Rules pick the content, the LLM only rewords it. `live_instruction` maps the snapshot to one line: short of the target → `JointTarget.detail_th`, past it → `over_detail_th`, on target → `PromptTemplate.good_lines` in rotation, last 9 s → `nearly_done_line`. `line_problem` rejects a reply that names a body part outside the exercise (`PromptTemplate.forbidden_words`), contradicts the direction or side, is not Thai, contains digits or is too long (60 / 130 chars); `fallback_line` is spoken instead, also when the LLM errors. Keep this guard: recorded runs with a free-form prompt told neck-stretch users to bend their knees and to straighten up when they had not tilted far enough. When adding an exercise, fill in `over_detail_th` and `forbidden_words`.

**Coach language (Thai / English).** `EngineConfig.language` is the start value; `PipelineEngine.set_language("th"|"en")` switches at any time (dashboard "Coach voice" picker, or the ไทย / English switch on the phone via `{"t":"control","action":"language","language":"en"}`). The engine owns the value: it is published as `VoiceStage.language`, both UIs follow it, and the phone's whole HUD is written in it (`net/Lang.kt`). Payloads carry `language`, so `feedback/languages.py` prompts, checks and falls back in one language per request (Thai: `coach_rules.py` + `prompt_th.py`; English: `coach_en.py`), and a reply in the language just switched away from is logged but not shown or spoken. Cues of both languages are cached at startup (`engine.ALL_CUES`; `en_` prefix), and `voices/coach.wav` speaks both. A side-change cue must stay under the 3 s transition. A new exercise needs `detail_en` / `over_detail_en` / `prompt_en`.

Hold-mode live cadence: one line at `EngineConfig.live_first_delay_s` (4 s) and then every `live_submit_interval_s` (5.5 s), based on the median angle of the last second. A reply counts only for the exact payload submitted (`LLMWorker.latest_for`) and only if the error direction has not changed since. `TTSWorker.submit_feedback(finish_by=)` drops a line that would run past the end of the hold, countdown numbers are skipped when > 0.5 s late, and `trim_silence` cuts the padding VoxCPM2 adds to short phrases, so coaching never delays a cue.

### Model artifacts

All models live under `./models/` (gitignored) and are downloaded by `scripts/download_models.py`:

- `models/rtmlib_cache/` — YOLOX + RTMPose ONNX, all three rtmlib tiers cached (tiny/m/x detectors, s/m/x pose). `Pose2D` defaults to **`mode="balanced"` (YOLOX-m + RTMPose-m) + `accelerator="coreml"`** (Apple Neural Engine). Benchmarks (`docs/perf/2026-05-23-coreml-experiment.md`): balanced is 8.7 fps on CPU but 54 fps on CoreML, with noticeably better keypoint accuracy than lightweight — the upgrade is what makes the 2D-direct CVA / forward-head metrics reliable. CoreML uses `RequireStaticInputShapes=1` + `ModelFormat=MLProgram` so the dynamic-shape YOLOX NMS subgraph falls back to CPU (dodges the zero-detection crash). It also sets `ModelCacheDirectory=models/coreml_cache` (gitignored) + `SpecializationStrategy=FastPrediction` so the compiled `.mlmodelc` persists across launches instead of recompiling both models every start (Pose2D construction ~0.5 s cold → ~0.1 s warm). ORT never invalidates this cache — clear `models/coreml_cache/` if you swap a model file or change EP options. `Pose2D` also pins `intra_op_num_threads=2` (faster *and* ~80% less CPU than ORT's all-cores default on M-series).
- `models/motionbert/checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin` — MotionBERT-Lite weights (HF: `walterzhu/MotionBERT`). Visualization-only (see "2D-direct measurement").
- **No LLM weights here.** The Thai coach is the `local-mtp` Qwen3.5-9B endpoint (`~/Dev/ai_project/local_mtp_agent/models/Qwen3.5-9B-MTPLX-Optimized-Speed`, owned by that checkout). `models/qwen3_5_4b_mxfp4/` was deleted when the app moved to the endpoint (2026-09-02) and `mlx-vlm` was dropped from the dependencies.
- `models/voxcpm2/8bit/` — VoxCPM2 Thai TTS, 3.0 GB, downloaded by `scripts/download_models.py` (or standalone via `hf download mlx-community/VoxCPM2-8bit --local-dir models/voxcpm2/8bit`). `bf16` (5.0 GB) and `4bit` (2.3 GB) variants exist; 8-bit is the default.

`vendor/motionbert/` is a checked-out copy of the upstream MotionBERT repo (gitignored as `vendor/`). `pose3d.py` does `sys.path.insert(0, MOTIONBERT_DIR)` and imports `lib.model.DSTformer` + `lib.utils.tools.get_config` from it. The config file at `vendor/motionbert/configs/pose3d/MB_ft_h36m_global_lite.yaml` is required at construction time. If `vendor/` is missing or wiped, `Pose3D` cannot be constructed — re-clone MotionBERT into `vendor/motionbert/`.

### Threading model

Four background threads, all daemonized (five with `source="phone"`):

1. **WebcamCapture._loop / IPWebcamCapture._loop** — pulls frames, keeps only the latest. `read_latest()` returns a copy with timeout. `IPWebcamCapture` (`src/camera/`) is a drop-in source that streams an Android IP Webcam app's MJPEG feed over the LAN (`iter_jpeg_frames` parses the stream; reconnects on drop); the dashboard's control bar picks `webcam` vs `ip` + URL + **Rotate** (0/90/180/270° clockwise, default 270° for `ip` — a phone held in portrait streams its landscape sensor frame, so the person arrives sideways; `camera.ip_webcam.rotate_frame` turns it upright *before* letterboxing), which become `EngineConfig.source` / `.url` / `.rotate` and are resolved to a capture object by `camera.build_capture` inside `PipelineEngine._load()`. It is the first step toward the streaming-server direction below.
2. **`PipelineEngine._loop`** (the engine thread) — owns pose inference, measurement, scoring, the routine FSM, and publishing; it is the thread every other daemon thread ultimately feeds.
3. **`LLMWorker._loop`** — condition-variable wait, drop-stale submission.
4. **`TTSWorker._loop`** — condition-variable wait, drop-stale submission (same shape as `LLMWorker`); synthesizes then plays audio, archiving each clip via `engine.audio_archive.AudioArchive`.
5. **`mobile-gateway`** (`source="phone"` only) — `mobile.gateway.MobileGateway`, an asyncio `websockets` server on its own thread. The Android thin client pushes protocol-v1 frames (24-byte header + JPEG) into a one-slot drop-stale buffer; `mobile.capture.StreamCapture` (built by `camera.build_capture("phone")`) decodes only the frames the engine reads, turns them upright from the per-frame rotation and letterboxes them. The gateway is a process singleton (`get_gateway`) that outlives engine rebuilds, so the phone stays connected across Stop → Start. A phone gap is survivable: `StreamCapture.reconnectable` makes `_loop` emit `CAMERA_LOST`, auto-pause the routine (clock rewound to the last frame) and wait — not go to `error`; on reconnect it emits `CAMERA_CONNECTED` and stays paused until ▶. **Disconnect is not a gap:** the app's button closes with `(1000, "bye")` (`protocol.GOODBYE`), which the gateway counts (`departures`) and `StreamCapture.take_departure()` reports once; `_loop` then returns True and `_run` calls `_reset_for_next_phone()` — recordings saved, a new `runs/` session if a routine had started, an empty snapshot, status `loading` with the camera step waiting — so the dashboard is back on the QR with the models still loaded, and waits without a timeout. A finished routine keeps its results up until its phone disconnects or is gone for `_FINISHED_GONE_S` (10 s). The camera panel shows the QR whenever no phone is on the line (`needs_pairing`), also during a gap. While loading, the engine starts the gateway at the camera step and only waits for the phone at the *end* of `_load()`, so pairing overlaps the model load. Downlink (15 Hz): `state`, forwarded cue events, and `pose` (`mobile/rig.py`: keypoints mapped back through the letterbox into the *upright, unmirrored uplink frame* — `space: "upright_norm"` — plus the neck-stretch guide line computed next to `head_lateral_tilt_2d`, graded by `guide_level` on the baseline-relative error vs the target (±35°, tolerance 10°): `good` ≤ half the tolerance (green), `near` within it (yellow), `off` outside or unmeasured (red) — graded only in HOLD, `neutral` (white) during the countdown; the phone draws the green/yellow zones, the dashed target line, the measured head line in the level colour and a "เอียงอีก N°" / "ผ่อนกลับ N°" pill over its preview). Coach voice on the phone: a phone whose hello says `"audio": true` gets every TTS clip as binary type 0x02 (16-byte `AudioHeader` + WAV); `webui/runtime.attach_phone_gateway` sets `engine.set_audio_sink(gateway.send_audio)` (duck-typed — `src/engine` never imports `src/mobile`) and the engine's TTS player waits the clip out instead of `afplay`, so the Mac stays silent and cue pacing is unchanged; `send_audio` returning None (no phone / no audio / unplayable) falls back to the Mac. Spec/plan: `docs/superpowers/specs/2026-11-09-android-thin-client-design.md`, `docs/superpowers/plans/2026-11-09-android-thin-client.md`.

`Pose2D` / `Pose3D` themselves are not threaded; they run inline on the engine thread. The Streamlit script thread (`src/webui/`) is a read-only consumer — it never touches pipeline internals directly, only `EngineSnapshot` / `EventLog` / `MetricSeries` reads. Enforce the split at the module level: no module under `src/engine/` may import Streamlit, and no module under `src/webui/` may import a model (`Pose2D`, `Pose3D`, `ThaiCoachLLM`, `VoxCPMTTS`, …) — those imports stay behind `EngineDeps` factories, deferred until `PipelineEngine._load()` runs on its own thread. `src/mobile/` imports neither Streamlit nor a model; `src/engine/` reaches it only through `camera.build_capture` (and duck-typed `wait_for_client` / `status` / `reconnectable` on the capture), and the gateway's downlink is wired by whoever owns the engine (`webui/runtime.py` today).

## Testing notes

- Tests are split into five sections (see `tests/README.md` for the full inventory), **685 total** (141 `tests/pipeline`, 175 `tests/office_syndrome`, 106 `tests/engine`, 102 `tests/webui`, 161 `tests/mobile`): `tests/pipeline/` (shared pose pipeline), `tests/office_syndrome/` (current launcher mode — neck-stretch exercises, hold scoring, `RoutineFSM` (`test_routine`), TTS (`test_tts`)), `tests/engine/` (`PipelineEngine` and everything it publishes — `EngineSnapshot`, `EventLog`, `MetricSeries`, the audio archive, the overlay/encode helpers, `FakeEngine`), `tests/webui/` (the Streamlit dashboard — entry point, nav, page shell, formatting, log-page filtering, the preflight check, the fragment-container freeze guard (`test_fragment_containers`), and every panel component — all driven against `FakeEngine`, never real weights), `tests/mobile/` (the Android thin-client server side — wire protocol incl. the shared golden headers `tests/fixtures/mobile_protocol/` (video frame + audio clip), the pose/guide downlink (`test_rig`), TTS clip prep (`test_audio`), pairing/QR, the `MobileGateway` WebSocket server on an ephemeral port, `StreamCapture`, and phone-simulator end-to-end runs; real sockets, no weights). Run a single section with `uv run pytest tests/<section>`.
- `tests/conftest.py` adds `src/` to `sys.path` (pytest config also does this — both are intentional, removing one breaks `python -m pytest` invocations). Note: Pyright/Pylance does NOT honor pytest's `pythonpath`, so it flags `Import "calibration"/"analysis.camera_view"/... could not be resolved` for the `src/` modules — a known false positive; pytest resolves them fine.
- The `*_smoke.py` tests actually load the heavy models (RTMPose, MotionBERT) and will be slow/fail without `scripts/download_models.py` having run. They use `pytest.mark.skipif` against `tests/fixtures/...` and `models/...` paths anchored from `__file__`, so they skip gracefully when assets are missing. `test_llm_smoke.py` is gated on the `local-mtp` endpoint answering instead (it never starts the server itself — `local-mtp 9b` first).
- Pure-logic tests are fast and have no model dependency — prefer these when iterating on `analysis/` or `exercises/`. The pure-logic set: `test_angles` (incl. the 2D measurement cookbook), `test_angles_3d`, `test_camera_view`, `test_phases`, `test_hold_fsm`, `test_rules_hold`, `test_attention`, `test_types`, `test_exercises_base`, `test_exercises_registry`, `test_neck_stretch`, `test_calibration`, `test_prompt_th`, `test_worker`, `test_llm_client` (the endpoint client with an injected transport + fake `local-mtp`), `test_routine`, `test_tts`, plus everything under `tests/engine/` (`test_state`, `test_events`, `test_session`, `test_audio_archive`, `test_encode`, `test_overlay`, `test_timeline`, `test_fake`, `test_engine`, `test_engine_phone`) and `tests/webui/` (`test_entrypoint`, `test_nav`, `test_app_shell`, `test_format`, `test_logdata`, `test_video_panel`, `test_scoring_panel`, `test_skeleton2d`, `test_timeline_panel`, `test_timeline_transport`, `test_theme`, `test_audio_panel`, `test_preflight`, `test_fragment_containers`, `test_phone_source`) — both directories are pure-logic, exercised against `FakeEngine`, no weights.
- `test_llm_smoke.py` talks to the real `local-mtp` endpoint (skips when it is down); run it when touching `feedback/llm.py` or the prompts. It covers `HoldAnalysis` and `LiveSnapshot` generation.
- `test_exercise_pipeline_smoke.py` runs the full 2D → 3D → measure → score_frame glue for `NeckStretchLeft` against a fixture image — gated on RTMPose weights + the fixture being present.

## Development workflow

### Jupyter for per-stage debugging

Treat the pipeline as five separable stages and prefer iterating on each one in a notebook before wiring it back into `PipelineEngine`. The natural cut points match the module boundaries:

1. **Capture** (`capture`) — read a few frames, save as PNGs, sanity-check shape/FPS.
2. **2D pose** (`pose2d`) — feed a still image, scatter the 17 keypoints with `matplotlib`, overlay the COCO skeleton from `engine.overlay.SKELETON`.
3. **3D lift** (`pose3d`) — build a 27-frame window manually (or replay from a saved `.npy`), call `Pose3D.infer`, plot the result with `mpl_toolkits.mplot3d`.
4. **Analysis** (`analysis.*`) — these are pure functions; feed synthetic `PoseFrame`s and inspect `HoldAnalysis` / FSM transitions step-by-step.
5. **LLM** (`feedback.llm`) — call `ThaiCoachLLM.generate(payload, exercise=...)` directly with a hand-built `HoldAnalysis` or `LiveSnapshot`; useful for prompt tweaking without running the camera loop. It just needs `local-mtp 9b` running (the constructor starts it otherwise).

Notebook conventions:

- Launch via `uv run jupyter lab` (add `jupyter` with `uv add --dev jupyter` if it isn't present yet) so the kernel sees the project's `.venv`.
- Keep exploratory notebooks under `notebooks/` (gitignored if they balloon with model outputs); promote stable cells into `tests/` as pure-logic tests once the behavior is settled.
- For attention/heatmap visualizations use `matplotlib.imshow` with `cmap="jet"` and alpha-blend over the frame.
- For skeleton plots, draw bones with `SKELETON` from `engine/overlay.py` so the topology matches what the user sees in the panel (`webui/components/skeleton2d.py` does exactly this).
- Heavy models survive across cells — don't re-instantiate `Pose2D` / `Pose3D` unless you actually need to; reuse the existing object to keep MPS memory pressure down. (`ThaiCoachLLM` is a cheap HTTP client; the model lives in the `local-mtp` server process.)

### Tools available beyond the standard set

- **Python LSP** — use it to jump to definitions, find references, and rename symbols when navigating the codebase. Preferred over `grep` for symbol-level questions ("where is `coco17_to_h36m17` called from?", "what implements `on_rep_complete`?").
- **context7 MCP plugin** — fetch current docs for `mlx-audio`, `rtmlib`, `torch` (MPS specifics), `mediapipe`/`opencv-python`, `huggingface_hub`, FastAPI/Starlette, WebRTC libs, etc. Use whenever an API surface might have drifted from training data, especially before writing integration code against `mlx-audio` or MotionBERT internals.

## Long-term direction: streaming server for mobile client

The end-state target is **not** a desktop OpenCV app, and the OpenCV-GUI cutover
in this doc (`src/app.py`, `src/screens.py`, `src/render.py` — all deleted) was
a step toward that, not the destination. `PipelineEngine` already runs headless
on its own thread and streams state to a UI consumer via polling
(`EngineSnapshot` / `EventLog` / `MetricSeries`); the production shape swaps
that consumer from an in-process Streamlit script to a remote mobile client, and
the polling to a push protocol. Concretely, a production server:

- Accepts a streaming video feed from a mobile client (WebRTC / WebSocket / HTTP-multipart — undecided; flag this when relevant).
- Runs the same per-frame pipeline (2D → 3D → FSM → score → LLM-on-hold-boundary) on the server.
- Streams back, per frame or per event:
  - 3D rig keypoints (the `(17, 3)` array already published as `PoseStage.rig_3d`) for the client to render.
  - Phase + live score updates (already `RoutineStage` / `ScoringStage`).
  - Thai coaching text generated on hold completion (already `LLMStage`).

Implications when making changes today:

- Keep `src/engine/` independent of any UI framework — no Streamlit imports, and (a holdover from the OpenCV era, still true) no `cv2.imshow` / `waitKey`; those calls now live only in the standalone `python -m camera` preview tool (`src/camera/__main__.py`), never in the pipeline. New analysis logic must not assume a display is attached.
- Avoid coupling routine/score state to the UI layer; `src/webui/` must remain a pure, read-only consumer of `EngineSnapshot` / `EventLog` / `MetricSeries` — never reach into `PipelineEngine` internals.
- Frame I/O: `WebcamCapture`, `IPWebcamCapture` and now `mobile.capture.StreamCapture` (the Android thin client over a WebSocket) share the `start()` / `read_latest(timeout)` / `read_latest_with_ts(timeout)` / `stop()` contract — preserve it on any new source (a WebRTC track would slot in behind the same seam). The remaining production step is a headless entry point (engine + gateway, no Streamlit).
- `LLMWorker`'s drop-stale design is correct for the streaming case too; preserve it rather than queueing. `TTSWorker` mirrors the same design for audio.

## Repo conventions

- Acceptance targets from the README (kept for orientation, not yet automated): 2D overlay ≥25 FPS, 3D rig ≥5 Hz, Thai feedback within 3 s of hold completion.
- Thai feedback wording (`prompt_th.py`) is intentionally short and polite — match the existing tone. The coach is **female** (`voices/coach.wav` = `sparkly_cheer_coach_take2`, a bright young female voice, promoted 2026-11-22): every line ends in ค่ะ / นะคะ (คะ for questions), never ครับ. `SYSTEM_TH_HOLD` asks for it and `to_female_particles` rewrites whatever ครับ the 9B model still emits (measured 1/12 replies) in `ThaiCoachLLM.generate`; keep both, and keep fixed cue phrases (`engine.CUE_PHRASES`) in the same register.
- Design specs & plans:
  - Original squat coach (code deleted; kept for historical reference): `docs/superpowers/specs/2026-05-18-pose-form-coach-design.md` (impl plan: `docs/superpowers/plans/2026-05-18-pose-form-coach.md`).
  - 3D scoring upgrade: `docs/superpowers/specs/2026-05-19-3d-scoring-design.md`. (Superseded by the 2D-direct decision; kept for historical reference.)
  - Office syndrome stretches: `docs/superpowers/specs/2026-05-22-office-syndrome-stretches-design.md` (impl plan: `docs/superpowers/plans/2026-05-22-office-syndrome-stretches.md`).
  - CPU reduction + 2D-direct measurement coverage: `docs/superpowers/plans/2026-05-23-cpu-and-2d-improvements.md`.
  - Streamlit demo dashboard (current entry point): `docs/superpowers/specs/2026-08-23-streamlit-demo-dashboard-design.md` (impl plan: `docs/superpowers/plans/2026-08-23-streamlit-demo-dashboard.md`).
- Performance notes: `docs/perf/2026-05-23-baseline.md` (ONNX thread sweep + inference-cadence throttle for Workstream A — note its tables measure `lightweight+cpu`, not the app's `balanced+coreml`; the same doc records the real config numbers and Workstream B: frame-dedup + 30 fps cap, Thai-text sprite cache, CoreML model cache), `docs/perf/2026-05-23-coreml-experiment.md` (CoreML/ANE per-model-size benchmark + the balanced+CoreML default decision), `docs/perf/2026-08-30-streamlit-gc-stall.md` (the dashboard fps regression: Streamlit's per-rerun `gc.collect(2)` held the GIL ~70–110 ms ~9×/s and halved camera fps — fixed by `runner.postScriptGC=false` in `.streamlit/config.toml` + `main.py`, plus `gc.freeze()` after `PipelineEngine._load()`; **keep both** when touching the launcher or the load path). `docs/perf/2026-11-14-phone-stream.md` (the Android thin-client path on the real pipeline via `scripts/phone_e2e_check.py`: engine 28 fps from a 30 fps phone uplink, 0.6 ms server decode/frame, phone loss detected in ~2 s and auto-paused).
