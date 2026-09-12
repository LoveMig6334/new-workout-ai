# Streamlit Demo Dashboard — Design

**Status:** approved 2026-08-23
**Supersedes for the UI layer:** `2026-05-23-neck-stretch-realtime-demo-design.md` (the OpenCV screens)
**Related:** `2026-05-22-office-syndrome-stretches-design.md` (exercise data model — unchanged)

## 1. Problem

The project currently ships an OpenCV desktop loop (`src/app.py` + `src/screens.py`)
that is a debugging harness, not a demo. For a presentation we need to *show the AI
workflow*, not just its output: the audience should see the camera feed, the pose
model's COCO-17 rig, the measured angle against its rule-based target band, the
Thai text the local LLM produced, the voice clip that was synthesized from it, and
where all of that sits on the timeline of a 2-minute stretching routine.

At the same time the project scope has been narrowed by the team:

- The pose-estimation **model-compression research track is closed** — no more
  experiments, no more tweaking the 2D model.
- The **3D lift stays, visualization-only**, including in the web UI.
- **Neck stretch is the only exercise that must work end to end.** The other five
  are listed in the UI as a visible expansion path — a "coming soon" caption under
  the exercise picker (`st.selectbox` cannot disable individual options).

## 2. Goals

1. A single-page Streamlit dashboard showing all six pipeline components live.
2. A second page holding the detailed structured log, metric history, and the
   session's audio archive.
3. A left navigation rail with **Home** and **Log**, collapsible via a button.
4. Every synthesized utterance archived as a replayable **MP3**, listed in the UI.
5. A **timeline** of the whole routine: what is planned, what already happened,
   and where the dynamic events (voice cues, coaching, drift) landed.
6. Runs on the demo laptop with one command, degrades gracefully when a model,
   camera, or API key is missing, and can be rehearsed with no camera attached.

## 3. Non-goals

- Containerization or remote hosting. MLX, CoreML/ANE and `afplay` are
  Apple-Silicon-host-only; the dashboard is served from and consumed on the
  demo laptop (`localhost`).
- Browser-side audio playback of *live* cues. Audio plays through the laptop speakers via the
  existing `TTSWorker`/`afplay` path; the browser only *replays the archive*.
- Improving scoring accuracy for the five non-neck exercises.
- Multi-user sessions. One engine, one session, one browser tab.

## 4. Key architectural decision: headless engine + dumb UI

Streamlit's execution model reruns the page script on every interaction. A 30 fps
pose pipeline cannot live inside that model. So the pipeline is extracted from the
OpenCV loop into a **headless engine** that owns its own thread and all state:

```
                       ┌──────────────────────────────────────────┐
                       │ PipelineEngine (daemon thread)           │
  camera ──────────────▶  capture → Pose2D → view gate → measure  │
  (webcam | ip webcam) │  → score_frame → RoutineFSM → events     │
                       │  → LLMWorker → TTSWorker → AudioArchive  │
                       │  (+ Pose3D lift @6 Hz, visualization)    │
                       └──────────────┬───────────────────────────┘
                                      │ publishes (lock-protected)
                     ┌────────────────┼─────────────────┐
                     ▼                ▼                 ▼
              EngineSnapshot      EventLog         MetricSeries
              (immutable,        (append-only,     (ring buffer,
               latest state)      seq-numbered)     angle history)
                     │                │                 │
                     └────────────────┼─────────────────┘
                                      │ polled by st.fragment(run_every=…)
                       ┌──────────────▼───────────────┐
                       │ Streamlit UI (pure consumer) │
                       └──────────────────────────────┘
```

Consequences that make this the right long-term shape (matches CLAUDE.md's
"streaming server for mobile client" direction):

- The engine imports **no Streamlit and no `cv2.imshow`/`waitKey`**. It is the
  same object a future FastAPI/WebRTC server would wrap.
- The UI never blocks the pipeline and never holds model handles. It reads
  immutable snapshots.
- Because the UI only consumes a small read API, a **`FakeEngine`** implementing
  the same protocol can drive the entire dashboard with zero models loaded — used
  for UI tests and for rehearsing the demo on a plane.

### 4.1 Read API (`EngineHandle` protocol)

```python
class EngineHandle(Protocol):
    def start(self) -> None: ...              # load models + open camera (async)
    def begin_routine(self) -> None: ...      # user pressed Start
    def stop(self) -> None: ...
    def snapshot(self) -> EngineSnapshot: ...
    def events_since(self, seq: int) -> list[PipelineEvent]: ...
    def metrics(self) -> MetricSeries: ...
    def session(self) -> SessionPaths: ...
```

`snapshot()` returns a frozen dataclass with one sub-snapshot per UI component:
`camera`, `pose`, `scoring`, `llm`, `voice`, `routine`. Video frames travel as
pre-encoded JPEG **bytes** (encoded on the engine thread, downscaled), so the UI
thread never touches OpenCV. Snapshot dataclasses that carry `np.ndarray` fields
(keypoints, 3-D rig) are `frozen=True, eq=False` — array equality is ambiguous,
so snapshots are compared by `seq`, never by `==`.

`FakeEngine(config=None, clock=time.monotonic, runs_dir=None)` is the single
constructor signature the UI depends on. It deliberately skips POSITIONING /
calibration (`begin_routine()` jumps to the first countdown) and does not emit
`CALIBRATED`; the positioning screen is verified on real hardware at cutover.

### 4.2 Refresh strategy

Each UI component polls at the rate it deserves, via independent
`@st.fragment(run_every=…)` functions:

| Fragment            | Rate    | Payload                              |
|---------------------|---------|--------------------------------------|
| control-bar status  | 1.0 s   | status pill, elapsed, fps, load steps |
| camera video        | 0.3 s   | ~25 KB JPEG @ 960 px                 |
| pose video          | 0.5 s   | ~25 KB JPEG @ 960 px                 |
| angles / scoring    | 0.25 s  | numbers + plotly gauge               |
| timeline            | 1.5 s   | numbers + markers                    |
| LLM + voice         | 2.0 s   | text + clip list                     |
| voice archive       | 6.0 s   | up to 12 audio players               |
| 3D rig (plotly)     | 3.0 s   | (17, 3) array                        |
| Log page table      | 1.0 s   | new events since last seq (accumulated in session state) |

**These rates are a measured budget, not a preference.** Every fragment tick is
a full browser→server rerun request, and each rerun costs Streamlit real Python
work (script-runner setup, deepcopy of the cursor/dg stack, protobuf build +
serialize + hash per element, websocket framing). That work competes with the
`PipelineEngine` daemon thread for the interpreter, and the pipeline loses
badly. Measured on an M5 Max with the real engine, one dashboard tab open:

| total fragment reruns/s | engine camera fps | 2D infer | 3D lift |
|---|---|---|---|
| 28.3 (the rates this spec originally called for) | **1.0** | 134–272 ms | **4.7–5.3 s** |
| 14.2 | 3–8 | 18–271 ms | 5–650 ms |
| 7.1  | 10–17 | ~20 ms | ~6 ms |
| 0 (tab navigated away) | 15–16 | 19–31 ms | 6–8 ms |

The rates in the table sum to ~9.3 reruns/s and hold the engine at 9–16 fps with
the dashboard open. Raising any of them eats directly into pipeline throughput —
re-measure before changing one. (`sys.setswitchinterval()` was tested and makes
no difference: the cost is raw Python work volume, not GIL switch fairness.)

Everything the audience expects to move must live inside a fragment — in
particular the control-bar status/elapsed/fps and the model-loading progress
list, which would otherwise freeze for the whole ~40 s load. Plotly charts use
**constant** element keys (`rig3d`, `gauge`, `timeline`); a changing key remounts
the component and loses the user's 3-D drag rotation.

**Every `run_every` fragment must be called as the only child of a container the
main script owns** (a plain `st.container()` or a column) — never as a bare
sibling of other elements. Streamlit drops a fragment's still-unsent deltas from
the browser queue right before that fragment reruns; if the fragment's container
block has later siblings, the drop punches a hole in the delta stream, the
frontend throws `Bad delta path index …` inside a React commit and unmounts the
whole app (blank page + websocket teardown traceback on the server). See the
docstring in `src/webui/pages/home.py` and
`tests/webui/test_fragment_containers.py`.

If perceived video latency is unacceptable at the rehearsal, the documented
upgrade is a stdlib MJPEG server on a side port embedded as an `<img>`; it is
deliberately *not* built up front (one transport, fewer moving parts).

## 5. UI specification

### 5.1 Shell

```
┌──────┬──────────────────────────────────────────────────────────────┐
│ ☰ ◀  │  Source [webcam ▾] [url……]  Exercise [ยืดคอ ▾]  ▶ Start  ■ Stop │
│      ├──────────────────────────────────────────────────────────────┤
│ Home │  status pill · elapsed 01:07 · 28.4 fps · engine ready       │
│ Log  │                                                              │
│      │  … page content …                                            │
└──────┴──────────────────────────────────────────────────────────────┘
```

- Navigation lives in `st.sidebar`: two full-width buttons, the active one
  `type="primary"`.
- The **minimize button** (`◀`) sets `st.session_state.nav_collapsed`; when
  collapsed the app injects `[data-testid="stSidebar"]{display:none}` (and hides
  `[data-testid="stSidebarCollapsedControl"]`) and renders a `☰` restore button
  at the top-left of the main area. Streamlit's own chevron remains as a
  fallback if the selector ever drifts. Version floor `streamlit>=1.49,<2`
  (`width="stretch"` API).

### 5.2 Home — the six components

One page, top to bottom. Every panel is wrapped in the same "stage card" chrome:
title, a status pill (idle / active / ok / warn / error) and a latency badge, so
the audience can see which stage just fired.

1. **Camera input** — live frame, source badge (`webcam` / `ip:<host>`),
   resolution, capture fps, connection state.
2. **Pose estimation** — the same frame with the COCO-17 skeleton, shoulder line
   and nose-to-mid-shoulder tilt reference drawn on it; mean keypoint confidence,
   per-keypoint confidence for the five gating joints, `classify_view()` result
   with an ok/warn pill, inference ms. Beside it (same row, `st.columns([2, 1])`),
   the **3D rig** as a plotly 3-D line plot, explicitly labelled *visualization
   only*.
3. **Angles & rule-based scoring** — a plotly gauge of the measured
   `head_lateral_tilt` (baseline-subtracted) with the target band drawn as a
   coloured zone, the in-target lamp, the live violation list with Thai hints and
   severity bars, and the live 100-point breakdown (duration / precision /
   stability) plus per-set scores.
4. **LLM** — engine name, the exact prompt last submitted (collapsed by default),
   the Thai response, generation latency, and submit/result counters. Makes the
   drop-stale behaviour visible.
5. **Voice** — TTS engine in use, "speaking now" indicator, and the session's
   audio archive: every clip as a row with kind (cue / coaching / summary), the
   Thai text, and an `st.audio` player. This is requirement 5's replay list.
6. **Timeline** — full width. A horizontal strip of the planned routine
   ([countdown → hold → transition] × 4 → summary, `t0` = end of positioning)
   with completed segments filled, the active one drawn as a filled bar of
   `duration × progress` plus a dim remainder, and dynamic markers (voice cue
   *played*, coaching spoken, drift, bad framing) pinned at their actual
   offsets. POSITIONING has no fixed length, so it is shown as a pre-`t0` pill
   rather than a planned segment. Marker events are emitted at *play* time —
   cue clips are pre-synthesized before `t0`, so synthesis-time stamps would
   fall off the left edge of the strip. Below it, a "next up" list of the
   upcoming three entries.

### 5.3 Log page

Session picker (current run + any previous `runs/*`), then:

- Filterable event table (by stage, by kind, free-text) over the full
  `PipelineEvent` stream.
- Angle-history chart: measured tilt vs the target band over time, shaded by set.
- Per-set score table and the aggregate (live from the engine snapshot for the
  current run; from `manifest.json` for recorded runs).
- Audio archive table with players and file paths.
- Downloads: `events.jsonl`, `metrics.csv`, `manifest.json` (rendered outside
  the polling fragment so the buttons aren't re-registered every second).

## 6. Session artifacts

Every run writes a self-describing directory — this is what makes the demo
reviewable after the fact and what the Log page replays:

```
runs/2026-08-23T14-05-12/
  manifest.json        # config, model versions, start/end, aggregate score
  events.jsonl         # every PipelineEvent, one JSON object per line
  metrics.csv          # t, tilt_deg, target_deg, in_target, set_index, score
  audio/
    index.json         # [{clip_id, kind, text, path, ts, duration_s}]
    0001_cue_count_3.mp3
    0002_coach.mp3
```

Clip filenames are `NNNN_<kind>[_<ascii-slug>].<fmt>` — cues use their cue key
as the slug; Thai coaching text contributes no slug (combining marks are not
`isalnum()`, so a text-derived slug would be mangled). `index.json` stores paths
**relative to `audio/`** so a copied `runs/<id>/` still replays; consumers join
with the session's audio dir and pass the right MIME type to `st.audio`
(`audio/mpeg` for MP3).

MP3 encoding goes through `ffmpeg` (PATH first, then `imageio-ffmpeg`'s bundled
binary). If neither is available the original WAV/AIFF is kept and flagged in
`index.json` — `st.audio` plays both, so the demo never loses the replay list.

## 7. Scope removals

Confirmed with the team; git history retains everything.

| Removed | Reason |
|---|---|
| `research/` (compression track), `tests/compression/`, `pythonpath = ["…","research"]` | Model-compression research closed |
| `StudentPose2D` in `src/pose2d.py` | Runtime loader for the compressed student model; dead with the above |
| `SquatFSM`, `PhaseState`, `RepAnalysis`, `analysis/rules_squat.py`, squat prompt path, `tests/squat/` | Rep-based mode, unreachable and out of scope |
| `src/app.py`, `src/screens.py`, `src/selector.py`, `src/render.py`, `src/test_2D_3D.py`, `tests/pipeline/test_render.py`, `tests/office_syndrome/test_app_loop.py`, `tests/office_syndrome/test_screens.py` | Replaced by the engine + Streamlit UI |
| `notebooks/compression_pipeline/` | Research-track notebooks importing the deleted `compression` package |
| `pycocotools`, `coremltools` deps | Used only by `StudentPose2D` |

Preserved deliberately: `HoldFSM` (unused by the routine but tested infrastructure
for future exercises), all ten exercise definitions, the whole `analysis/` 2D
cookbook, `src/evaluation/scoring_eval.py`, and the perf/eval scripts. `render.SKELETON`
moves to `engine.overlay.SKELETON`; the stretch notebooks and CLAUDE.md's Jupyter
section are repointed. The VoxCPM2 download already lives in `scripts/download_models.py`; the stale "not yet in download_models.py" note in CLAUDE.md is corrected.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Streamlit fragment polling makes video look laggy | Downscale + JPEG on the engine thread; MJPEG upgrade documented and scoped |
| `[data-testid="stSidebar"]` selector drifts between Streamlit versions | Pin a version range; native chevron is the fallback; manual verification step |
| Model load (~40 s) makes the app look broken on launch | Explicit `loading` steps in the snapshot, rendered as a progress list *inside a polling fragment* |
| `stop()` while models are still loading | `_load()` checks the running flag between steps; `stop()` joins the engine thread without a timeout while status is `loading`; `start()` refuses a second thread |
| LLM `generate()` raises mid-demo | `_TimedLLM` clears `busy` and emits `LLM_RESULT` with the error text instead of sticking |
| macOS camera permission prompt for the `streamlit` subprocess on first launch | Runbook: launch once beforehand from the same terminal app |
| Camera/model missing on stage | Engine reports `error` per stage and keeps running; `FakeEngine` demo mode as the last-resort rehearsal path |
| Two processes fighting for the camera (old OpenCV app still around) | OpenCV app deleted in the cutover task, not left as a parallel entry point |
