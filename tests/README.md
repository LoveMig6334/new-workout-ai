# Tests

Five sections, each runnable on its own with `uv run pytest tests/<section>`.

## `tests/pipeline/` — shared pose pipeline (139 tests)

The stages every exercise mode runs through. Owns:

| File | Module under test |
|---|---|
| `test_angles.py` | `analysis/angles.py` (2D joint angles, COCO-17, **incl. the 2D-direct measurement cookbook**: `head_lateral_tilt_2d`, CVA, forward-head, neck-flexion, shoulder asymmetry/protraction, wrist extension) |
| `test_angles_3d.py` | `analysis/angles_3d.py` (3D angles, H36M-17 — used by the visualization-only rig) |
| `test_camera_view.py` | `analysis/camera_view.py` (`classify_view` → FRONT / THREE_QUARTER / SIDE / UNKNOWN) |
| `test_attention.py` | `analysis/attention.py` (heatmap aggregation) |
| `test_capture.py` | `capture.py` (webcam thread) |
| `test_pose2d_smoke.py` | `pose2d.py` (RTMPose, gated on RTMPose weights) |
| `test_pose3d_smoke.py` | `pose3d.py` (MotionBERT lift, gated on MotionBERT weights + `vendor/motionbert/`) |
| `test_types.py` | `analysis/types.py` (`PoseFrame`, `RuleViolation`, `HoldAnalysis`, `LiveSnapshot`) |
| `test_worker.py` | `feedback/worker.py` (`LLMWorker`, drop-stale + kwargs forwarding) |
| `test_llm_client.py` | `feedback/llm.py` (`ThaiCoachLLM` as an HTTP client for the `local-mtp` Qwen endpoint: request shape incl. `enable_thinking=false`, `<think>` stripping, env overrides, `ensure_server` / `start_server` with an injected transport + fake `local-mtp`) |
| `test_llm_smoke.py` | `feedback/llm.py` against the real `local-mtp` endpoint (skips when it is not running — covers `HoldAnalysis` + `LiveSnapshot` payloads) |

## `tests/office_syndrome/` — timed-hold stretches mode (135 tests)

The active launcher mode. Owns the plug-in exercise architecture, per-user calibration, and the first registered exercise.

| File | Module under test |
|---|---|
| `test_hold_fsm.py` | `analysis/phases.py::HoldFSM` (state transitions, pause-on-drift, drift_count) |
| `test_rules_hold.py` | `analysis/rules_hold.py` (`score_frame`, smoothstep `smoothstep_multiplier` / `frame_multiplier`, `HoldAccumulator`, `score_hold`) |
| `test_exercises_base.py` | `exercises/base.py` (`JointTarget`, `TargetPose` incl. `valid_views`, `PromptTemplate`) |
| `test_exercises_registry.py` | `exercises/__init__.py::EXERCISES` (protocol conformance for all entries) |
| `test_neck_stretch.py` | `exercises/neck_stretch.py::NeckStretchLeft` (2D-direct measure, baseline-delta, `valid_views`) |
| `test_calibration.py` | `calibration.py` (`BaselinePose`, `calibrate_from_samples` filtering + `CalibrationError`) |
| `test_coach_rules.py` | `feedback/coach_rules.py`: which line fits the moment, and which LLM replies are rejected (wrong direction / side / body part, non-Thai, digits, length) |
| `test_coach_en.py` | `feedback/coach_en.py` + `feedback/languages.py`: the English coach's lines, rules and prompts, and picking the coach by `payload.language` |
| `test_prompt_th.py` | `feedback/prompt_th.py` hold builders (`build_live_prompt`, `build_hold_summary_prompt`); the female-coach system prompt and `to_female_particles` (ครับ → ค่ะ / นะคะ / question คะ; ผม = hair left alone) |
| `test_exercise_pipeline_smoke.py` | End-to-end: image → Pose2D → Pose3D → `NeckStretchLeft.measure` → `score_frame` (gated on RTMPose weights + `tests/fixtures/neck_stretch_left.jpg`) |

## `tests/engine/` — headless pipeline engine (92 tests)

`PipelineEngine` (`src/engine/engine.py`) is `src/app.py`'s old loop with every
OpenCV GUI call removed and every piece of state published instead of drawn —
this is what the dashboard actually runs against. All pure-logic; `test_engine.py`
exercises the full load → routine → finish lifecycle against fake capture/pose/LLM
deps, so no weights are needed anywhere in this section.

| File | Module under test |
|---|---|
| `test_state.py` | `engine/state.py` (`EngineSnapshot` + per-stage dataclasses, `MetricSeries`) |
| `test_events.py` | `engine/events.py` (`EventLog`: increasing seq, elapsed-from-origin, `since()`) |
| `test_session.py` | `engine/session.py` (`SessionPaths`: run directory layout, manifest round-trip) |
| `test_audio_archive.py` | `engine/audio_archive.py` (`AudioArchive`: sequential clip ids, mp3 encode, slugging) |
| `test_encode.py` | `engine/encode.py` (`to_jpeg` / `mirror` frame encoding for the UI) |
| `test_overlay.py` | `engine/overlay.py` (`draw_pose_overlay`, `SKELETON`, mirrored geometry) |
| `test_timeline.py` | `engine/timeline.py` (`plan_timeline`: routine segment offsets/durations) |
| `test_fake.py` | `engine/fake.py` (`FakeEngine`: same `PipelineEngine` surface, no weights, for UI rehearsal/tests) |
| `test_engine.py` | `engine/engine.py` (`PipelineEngine` end-to-end against fake deps: load steps, routine loop, events, snapshots) |
| `test_engine_phone.py` | `engine/engine.py` with `source="phone"` (models load while the camera step waits for the phone, pairing URLs in `CameraStage`, connect timeout → actionable error, prompt stop while waiting, phone gap mid-hold → `CAMERA_LOST` + auto-pause with the routine clock frozen → reconnect → resume finishes; no pause before the routine; link stats) |

## `tests/webui/` — Streamlit dashboard (100 tests)

The consumer side: `main.py` launches `src/webui/app.py`, which polls a
`PipelineEngine` (or `FakeEngine`, via `WORKOUT_UI_ENGINE=fake`) through
`st.fragment` pollers. All pure-logic — driven against `FakeEngine`, never real
weights or a real camera.

| File | Module under test |
|---|---|
| `test_entrypoint.py` | `main.py` (`build_command` / `main` — the `streamlit run` launcher, plus the `local-mtp start 9b` head start: `llm_start_command` / `start_llm_endpoint`) |
| `test_nav.py` | `webui/nav.py` (page rail, Minimize CSS) |
| `test_theme.py` | `webui/theme.py` (single-screen CSS: image cap, hidden header / auto-nav) |
| `test_app_shell.py` | `webui/app.py` (page renders without exceptions, KlaiSen branding, default page, sidebar buttons, ⚙ Setting sliders, the 5-step grid, timeline ▶ Play / ⏸ Pause) |
| `test_format.py` | `webui/format.py` (`fmt_clock`, `fmt_ms`, `status_pill`) |
| `test_logdata.py` | `webui/logdata.py` (event-row shaping, stage/kind filters for the Log page) |
| `test_video_panel.py` | `webui/components/video.py` (camera/pose caption strings) |
| `test_scoring_panel.py` | `webui/components/scoring.py` (scoring gauge figure, `score_line`) |
| `test_skeleton2d.py` | `webui/components/skeleton2d.py` (2D COCO-17 skeleton plot: bones, shoulder/tilt reference, confidence gating, selfie mirroring) |
| `test_timeline_panel.py` | `webui/components/timeline.py` (routine timeline figure + live event markers) |
| `test_timeline_transport.py` | `webui/components/timeline.py` (▶ Play / ⏸ Pause label + `on_play_pause` → `begin_routine` / `pause` / `resume`) |
| `test_audio_panel.py` | `webui/components/audio_panel.py` (voice clip label formatting) |
| `test_preflight.py` | `scripts/demo_check.py` (`preflight` rows, `format_rows` pass/fail rendering) |
| `test_phone_source.py` | `webui/runtime.py` + camera panel for `source="phone"` (picker option disables the IP inputs, Start shows the pairing view and attaches the gateway, webcam never touches it, real attach/detach) |
| `test_fragment_containers.py` | every `run_every` fragment is the only child of a main-owned container (regression guard for the dashboard freeze) |

## Shared fixtures

`tests/fixtures/` holds JPGs used by smoke tests:

- `standing_person.jpg` — used by `pipeline/test_pose2d_smoke.py`
- `neck_stretch_left.jpg` — used by `office_syndrome/test_exercise_pipeline_smoke.py`

Smoke tests reference fixtures via `Path(__file__).resolve().parent.parent / "fixtures" / "..."`. Model paths anchor from the project root via `parent.parent.parent`.

## Running

```bash
uv run pytest                          # everything
uv run pytest tests/pipeline           # shared pose pipeline only
uv run pytest tests/office_syndrome    # stretches mode only
uv run pytest tests/engine             # headless pipeline engine only
uv run pytest tests/webui              # Streamlit dashboard only
uv run pytest -k "not smoke"           # skip everything that loads heavy weights or needs the local-mtp endpoint
```

`tests/conftest.py` adds `src/` to `sys.path` so imports work as `from analysis.* import ...` without an editable install. `pythonpath = ["src"]` in `pyproject.toml` does the same for `python -m pytest`. Both are intentional; removing one breaks the other invocation.

## `tests/mobile/` — Android thin-client server side (147 tests)

The phone → Mac streaming path (spec: `docs/superpowers/specs/2026-11-09-android-thin-client-design.md`).
No weights and no phone: the gateway runs on a real socket on an ephemeral
port and is driven by the `websockets` client or the Python phone simulator.

| File | Module under test |
|---|---|
| `test_protocol.py` | `mobile/protocol.py` (24-byte v1 frame header and 16-byte audio-clip header (binary type 0x02) pack/unpack against the hand-assembled golden bytes in `tests/fixtures/mobile_protocol/` — the same fixtures the Android JVM tests read; hello `audio` flag; uplink JSON parsing; `state_message` / `event_message` projections, NaN → null) |
| `test_frames.py` | `camera/frames.py` (shared `rotate_frame` / `letterbox`, re-exported by `camera.ip_webcam`) |
| `test_pairing.py` | `mobile/pairing.py` (token, pair/USB URLs, request path + token check, QR PNG decodes back to the URL) |
| `test_gateway.py` | `mobile/gateway.py` (`MobileGateway`: 401/404 handshake, hello rules + 4400 closes, frame → slot → ack, drop-stale overwrite count, client replacement 4409, ping/pong, controls → attached engine, state pushed only on `seq` change, cue-event forwarding without replay, pose pushed once a frame was delivered, audio clips only to a phone whose hello asked for them, singleton) |
| `test_capture.py` | `mobile/capture.py` (`StreamCapture`: capture-seam contract — ts stable without new frames, copies, None on timeout/disconnect/stale; header rotation; letterbox; corrupt JPEG skipped; `build_capture("phone")`) |
| `test_sim.py` | `mobile/sim.py` + `scripts/phone_sim.py` + `python -m mobile` (end to end: frames arrive upright for every rotation, ≥ 25 fps with acks, drop-stale gate, controls/state round trip, late-connecting phone, headless preview snapshot) |
| `test_rig.py` | `mobile/rig.py` (pose downlink: keypoints back through the letterbox into the upright uplink frame; the neck-stretch guide — a nose on the tip measures exactly `target + baseline` per `head_lateral_tilt_2d`, mirror-safe, works without a nose; accuracy grading `guide_level` — green ≤ ½ tolerance, yellow ≤ tolerance, red outside/unmeasured, both sides; `neutral` during the countdown — plus the `current` measured head line and the green inner band; guide only for neck stretch in countdown/hold; NaN → null) |
| `test_audio.py` | `mobile/audio.py` (TTS clip → phone-playable WAV + duration; AIFF from `say` converted with `afconvert`; unplayable → None so the Mac plays it) |

