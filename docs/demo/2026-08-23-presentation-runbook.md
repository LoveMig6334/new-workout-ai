# Presentation Runbook — Workout AI Stretch Coach

This is written for whoever is about to stand up and demo this live. It assumes
no familiarity with the codebase — just the six dashboard panels and a
laptop.

## 30 minutes before

1. `uv run python scripts/demo_check.py` — everything green. If anything under
   "BLOCKING" is red, fix it now (each row prints the exact command to run);
   do not walk on stage with a blocking row still red.
2. `uv run python main.py`, press **▶ Start**, run one full 4-set routine.
   With the real engine this is a two-click Start: the first click builds and
   loads the models (~40 s, button disabled while loading); once the status
   pill flips to Ready, press **▶ Start** again to actually begin the
   routine. This warms the CoreML cache, the MLX kernels, the TTS voice and
   the cue-clip cache (`models/tts_cue_cache/` — the loading panel should
   then read `voxcpm · 9/9 cues from cache`, taking the TTS stage from ~9 s
   to ~2 s); the second run is noticeably faster and the coaching voice is
   noticeably more responsive.
3. Volume up. The coach speaks Thai through the laptop speakers.
   The whole Home page must fit the projector without scrolling: if it does
   not, open **⚙ Setting** in the sidebar and lower *Video panels 1–2 height* /
   *Chart panels 3–4 height* / *Timeline height* (or widen the video column
   with *Video column width*) (or untick *Show routine timeline*); drag the sidebar's
   right edge to give the grid more width, or press **◀ Minimize**.
   The timeline strip's **▶ Play / ⏸ Pause** starts and pauses the real
   routine (the routine clock freezes; camera and pose keep streaming) —
   use it to walk the audience through a hold one step at a time.
4. Close other camera apps (Zoom, Photo Booth, another browser tab with
   camera access) — they hold the device and the dashboard's camera panel
   will show a blank or frozen frame if it loses the race for it.
5. If using the phone camera: same Wi-Fi, IP Webcam app running, paste the
   URL into the control bar and confirm the camera panel shows the phone's
   view before you rely on it. Holding the phone upright streams the sensor
   frame sideways — the **Rotate** picker defaults to 270° for the `ip`
   source (90° was upside-down on the demo phone); if the person is still
   wrong pick 90° or 180°. Change it *before* pressing Start (it is part of the engine config).
6. Launch once from the same terminal app you'll use on stage so macOS grants
   camera access to the `streamlit` subprocess; a first-launch permission
   prompt looks like a `camera failed` stage — approve it and press
   Stop/Start.
7. The status pill's fps should sit at the camera's native rate (~28–30 fps
   on the built-in webcam) with the browser open. If it hovers around 12–15
   with RTMPose at ~45 ms, Streamlit's per-rerun garbage collection is back
   on — confirm `.streamlit/config.toml` still has `runner.postScriptGC =
   false` and that you launched via `main.py` (see
   `docs/perf/2026-08-30-streamlit-gc-stall.md`).
8. `ffmpeg` is optional; without it clips stay WAV and the Voice panel still
   replays them.
8. **Human check — the 2D skeleton.** Tilt your head left and right and
   confirm the red mid-shoulder → nose line in panel 3 follows you and the
   plot is mirrored the same way as the camera (your left is the screen's
   left).
9. **Human check — the Log page.** Switch to the Log page, click through the
   event-type multiselect filter (toggle a couple of types on/off and confirm
   the event list actually filters), and open the recorded-session dropdown
   to confirm past sessions list and load. This has only been verified through
   Streamlit's automated test harness, never click-driven in a real browser —
   do this once so you're not discovering a rendering quirk in front of an
   audience.

## The demo (about 4 minutes)

| Beat | What to say | What to point at |
|---|---|---|
| Setup | "Office-syndrome stretch coach — everything runs on this laptop, nothing leaves the machine." | Control bar |
| Start | Press ▶ Start (models are already warm from the run-through above, so this click begins the routine directly — on a cold process you'd need a second click once Ready), sit in frame | Camera panel |
| Pose | "RTMPose on the Neural Engine, 17 keypoints, ~18 ms a frame." | Pose panel + latency badge |
| Skeleton | "Panel 3 is the same COCO-17 keypoints the scorer reads, on a 2D plane — no 3D lift: MotionBERT was unreliable for seated desk framing, so we measure directly in 2D." | Skeleton panel |
| Angles | "The rule base measures head tilt against your own calibrated neutral, with a tolerance band." Tilt out of the band deliberately. | Gauge going amber |
| LLM | "A 4B Qwen writes the coaching line in Thai, on-device." Open the prompt expander. | LLM panel |
| Voice | "VoxCPM2 speaks it — same voice every time, cloned from one designed clip." | Voice panel + clip list |
| Timeline | "And this is the whole routine — every cue, every coaching line, pinned where it happened." | Timeline strip |
| Log | Switch pages. "Everything is recorded and replayable." | Log page |

## Mid-session: switching controls

**Press ■ Stop before switching Camera, Voice, or Exercise in the control
bar.** The running engine is a long-lived process holding ~6 GB of loaded
weights; it is cached on the engine-kind/runs-dir pair (kind is fake or real),
not on every control-bar field — the Camera/Voice/Exercise selectors are read
from session_state once, when the engine is built, and simply never re-read
after that. So changing the Camera, Voice, or Exercise selector while a
session is live changes nothing until you stop and restart. If you switch a
selector mid-routine and nothing happens, that is expected — press Stop,
change the selector, press Start again.

## Fallback ladder

1. Camera fails → switch the source selector to `ip` and use the phone.
   (Remember: press ■ Stop first if a session is already running — see
   above.)
2. A model fails to load → the error banner names the failing stage and the
   exact command to fix it (e.g. "pose2d failed to load: ... run
   `uv run python scripts/download_models.py`"). The banner also reminds you
   of the rehearsal fallback below.
3. Everything fails → quit and relaunch with
   `WORKOUT_UI_ENGINE=fake uv run python main.py`. The dashboard behaves
   identically with synthetic data — camera feed, pose, skeleton, angles,
   LLM text, voice clips and timeline are all simulated but structurally
   real. Say so plainly rather than pretending it's a live camera feed.
4. No network needed at any point — VoxCPM2 and Qwen are local. Only the
   `gemini` voice option needs the internet; if Wi-Fi is unreliable, don't
   switch to it on stage.

## Known limits to state honestly

- Only the neck stretch is scored end to end; the other five exercises are
  listed in the picker under "Coming soon" but are not implemented.
- The 25-second hold is wall-clock — the timer does not pause when form
  drifts. Drifting out of the tolerance band lowers the score instead of
  extending the hold.
- There is no 3D lift in the demo. MotionBERT (finetuned on full-body
  standing/walking Human3.6M data) produced structurally invalid output for
  a seated, upper-body-only desk framing, so it was dropped; every angle is
  computed directly from the 2D keypoints and panel 3 shows those keypoints.
- `WORKOUT_UI_ENGINE=fake` rehearsal mode is synthetic end to end — it is a
  faithful stand-in for rehearsing the UI, not a claim that the pipeline
  works without a camera or GPU.
