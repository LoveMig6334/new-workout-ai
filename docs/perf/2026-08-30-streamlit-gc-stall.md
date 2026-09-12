# 2026-08-30 — Dashboard regression: Streamlit's per-rerun `gc.collect` starved the engine

**Symptom (reported after testing the Streamlit dashboard):** camera fps and
pose-inference throughput both dropped sharply versus the retired OpenCV app,
even though `PipelineEngine._loop` is a line-for-line port of the old
`run_neck_stretch_routine` loop (same 30 fps cap, 6 Hz lift, frame dedup).

**Root cause:** Streamlit runs `gc.collect(2)` after *every* script **and
fragment** run (`ScriptRunner._on_script_finished`, gated on the hidden
`runner.postScriptGC` option, default `true`). The Home page has seven
`run_every` fragments (0.3–6 s) plus the 1 s status fragment — ~9 reruns/s.
With Qwen + VoxCPM + MotionBERT + the ONNX sessions loaded (~8 GB of Python
objects), each full collection walks the whole parameter tree while holding the
GIL for **70–110 ms**. The engine thread needs the GIL between its ONNX calls
(rtmlib pre/post-processing, the FSM, publishing), so it stalled ~10× a second.

**Fix:** `runner.postScriptGC = false` (`.streamlit/config.toml` + the explicit
flag in `main.py::build_command`), and `gc.collect(); gc.freeze()` in
`PipelineEngine._load()` once the weights are up, so the automatic gen-2
collections that any thread can trigger stay cheap too.

## Method

Real webcam (1280×720), RTMPose-m + YOLOX-m on CoreML, MotionBERT lift on,
M-series laptop. The dashboard was driven by headless Chrome over the DevTools
protocol (page open, ▶ Start clicked) with a probe thread inside the Streamlit
process sampling `engine.snapshot()` once per second. `gil_ms` = the maximum
overshoot of a 1 ms `time.sleep` in a probe thread over the last second, i.e.
how long a thread had to wait to get the GIL back. The "long C call" table comes
from a `sys.setprofile` hook on every thread that timed each `c_call → c_return`
and kept those above 15 ms.

## Results

| Run | LLM/TTS | UI | camera fps | RTMPose ms | GIL wait max |
|---|---|---|---|---|---|
| A headless engine | stub | none | 26.9 | 21.1 | — |
| B headless + synthetic UI thread (plotly build + `to_json` + image hashing at the fragment cadences) | stub | synthetic | 28.8 | 20.9 | — |
| C headless engine | **real** | none | 28.9 | 20.9 | 0.4 ms |
| D dashboard | stub | browser connected | 22.3 | 28.5 | — |
| E1 dashboard | real | browser connected | 14.3 | 36.6 | — |
| E2 same process, browser closed (fragments stop) | real | none | → 29 | → 18 | — |
| F dashboard, `sys.setswitchinterval(0.0005)` | real | browser connected | 13 | 20–30 | **65–130 ms** (unchanged) |
| **G dashboard, `postScriptGC=false`** | real | browser connected | **28.2** | **20.0** | 19.8 ms |
| **H dashboard, `postScriptGC=false` + `gc.freeze()`, routine started** | real | browser connected | **27.7** (min 22) | **23.3** | 19.4 ms |

Reading the table:

- A/B/C: the pipeline itself is fine; loaded weights alone cost nothing; plain
  Python work on another thread costs nothing. Whatever it was lived in
  Streamlit's own machinery.
- E1 → E2: closing the browser (which stops the fragments but leaves the engine
  and all models in the process) recovers full speed within seconds — the cost
  is per-rerun, not per-process.
- D vs E1: the *same* reruns hurt twice as much with the real LLM/TTS loaded —
  the cost scales with the number of live Python objects, i.e. it is the GC
  walking the model trees, not the fragments' rendering work.
- F: shrinking the interpreter switch interval 10× changes nothing, so the GIL
  holder is a single C call, not Python bytecode.
- The profiler named it directly:

  ```
  n= 454 max= 109.3ms  thread=ScriptRunner.scriptThread  fn=gc.collect  at script_runner.py:937 _on_script_finished
  ```

  454 collections in ~45 s of dashboard time, up to 109 ms each.
- G: turning the option off restores headless throughput with the browser
  connected. The residual ~10–20 ms GIL wait is the fragments' normal Python
  work (image hashing, plotly serialization, protobuf) and is invisible at the
  camera's 30 fps.

## Notes

- The old OpenCV app's on-screen "fps" counted **loop iterations** (capped at
  30 by the frame-period sleep); the dashboard's `CameraStage.fps` counts
  **new camera frames**. Do not compare the two numbers directly — the
  headless runs above use the dashboard's definition throughout.
- `gc.freeze()` is process-global and permanent. It is called once, after
  `_load()`, on the engine thread; weights live for the whole process, so the
  only thing lost is the ability to reclaim reference cycles that already
  existed at that instant (negligible). `FakeEngine` does not call it.
- `runner.postScriptGC` is a *hidden* Streamlit option (1.62.0). If a future
  Streamlit release renames or removes it, the symptom returns: ~70 ms GIL
  stalls at the fragment cadence, camera fps halved. Re-run the probe above
  (`gil_ms`) before blaming the pipeline.

## Displayed fps (follow-up, same day)

With the GC fix in, the engine reported 28 fps but the video panels still
*looked* like ~3 fps: the camera fragment polled every 0.3 s and the pose
fragment every 0.5 s (the original rerun budget, sized when every rerun cost a
100 ms collection). Measured in the browser with a `MutationObserver` on the
two `<img>` `src` attributes (headless Chrome, real pipeline):

| camera / pose `run_every` | displayed fps (cam / pose) | engine fps | RTMPose ms | GIL wait max | Streamlit py CPU |
|---|---|---|---|---|---|
| 0.3 s / 0.5 s (old) | 3.4 / 1.6 | 28.4 | 21.4 | 14.6 ms | ~95 % |
| 0.05 s / 0.1 s | 19.5 / 9.6 | 27.8 | 21.2 | 17.7 ms | ~150 % |
| **1/30 s / 1/15 s (new)** | **26.1 / 15.1** | 26.6 | 23.0 | 20.1 ms | ~140 % |

`_JPEG_INTERVAL_S` in the engine moved from 1/12 s to 1/30 s to match. The
remaining gap to the camera's 30 fps is Streamlit's per-rerun cost, not the
pipeline; a push transport (MJPEG / WebRTC) would close it, which is the
streaming-server direction anyway.

## Camera / pose panel blink (follow-up, 2026-09-10)

At 30 Hz the camera panel *blinked*: individual frames rendered as a blank
`<img>`. Cause, in Streamlit 1.62: `st.image(bytes)` registers the frame with
the `MediaFileManager`, which keys files by element position
(`_files_by_session_and_coord`), so each new frame at the same position orphans
the previous one — and `ScriptRunner` calls `remove_orphaned_files()` at the
end of **every** script run, fragment reruns included. The browser gets the
delta for frame N and fetches `/media/<hash>`; if fragment run N+1 (33 ms
later) has already deleted it, the request 404s and the image goes blank for
one frame.

Measured with a headless-Chrome `MutationObserver` on the two `<img>` tags
(`load` / `error` listeners), fake engine, loopback, idle machine, 20 s:

| frames                     | src swaps | failed loads |
|----------------------------|-----------|--------------|
| `st.image(bytes)` (before) | 890       | 6            |
| `data:` URL (after)        | 893       | 0            |

Fix: `webui/components/video.py::jpeg_data_url` inlines each JPEG as a
`data:image/jpeg;base64,…` URL. `image_to_url` returns `data:` URLs untouched,
so nothing is registered with the media manager, nothing is deleted, and the
frame needs no second HTTP round trip. Cost: the delta carries the base64
frame (+33 %), ~3–4 MB/s over the loopback websocket for two 30/15 Hz panels.

Same follow-up: the angle panel now polls at 0.25 s (was 0.75 s) and the engine
measures the head tilt on every frame the view allows, not only during HOLD,
so the gauge is a real-time readout from the first frame.
