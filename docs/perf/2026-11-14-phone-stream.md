# Phone stream on the real pipeline — 2026-11-14

Phase 2 exit check of the Android thin client
(`docs/superpowers/plans/2026-11-09-android-thin-client.md`), measured with
`scripts/phone_e2e_check.py` on an M5 Max: the real `PipelineEngine`
(`source="phone"`, RTMPose-m + YOLOX-m on CoreML, local-mtp Qwen3.5-9B, VoxCPM2
with audio muted) fed by the Python phone simulator over the mobile gateway on
loopback. The "phone" streams `tests/fixtures/neck_stretch_left.jpg` (500×500)
sideways with `rotation=90` at 30 fps, JPEG q70; the routine is the app's 4
alternating sets with a 5 s hold.

Scenario: ▶ pressed **from the phone** (gateway control) → mid-hold of set 1
the phone is killed → 3 s outage → the phone reconnects and presses ▶ (resume)
→ the routine runs to the summary.

```
uv run python scripts/phone_e2e_check.py            # prints the tables below
```

| Metric | Value |
| --- | --- |
| Uplink frame | 500x500 sensor, rotation 90, JPEG q70 ≈ 28 KB |
| Uplink at the gateway | 30 fps, 7.0 Mbit/s, 27 overwritten |
| Engine camera fps (holds, p50) | 28.0 |
| RTMPose infer (p50) | 23.2 ms |
| Server parse+decode+rotate+letterbox (p50) | 0.64 ms |
| Ack RTT (sim, p50, loopback) | 0.3 ms |
| Phone loss detected after | 2.1 s |

| Check | Result |
| --- | --- |
| engine ready with the phone connected | PASS — 3.1 s |
| camera step names the phone | PASS — phone · e2e-sim |
| phone ▶ started the routine and reached HOLD | PASS |
| snapshot carries the phone + live fps | PASS — 1280x720 @ 29 fps |
| phone loss → paused, not an error | PASS — detected in 2.1 s |
| routine clock frozen during the outage | PASS — hold 2.07 s → 2.10 s |
| CAMERA_LOST event logged | PASS |
| phone reconnected | PASS |
| phone ▶ resumed the routine | PASS |
| hold resumed where it stopped | PASS — 2.07 s → 2.17 s |
| routine finished | PASS — finished |
| all 4 sets completed | PASS — scores [20, 20, 20, 20] |
| CAMERA_CONNECTED after the loss | PASS |
| phone received state updates over the downlink | PASS — 463 state msgs; last phase done |
| engine fps ≥ 25 during holds | PASS — 28.0 |
| server decode+rotate+letterbox ≤ 5 ms | PASS — 0.64 ms |

## Reading the numbers

- **Engine fps 28 vs uplink 30.** The engine loop is pose-bound (RTMPose
  ~23 ms + overlay/JPEG for the dashboard), as with the webcam source; the
  gateway's one-slot buffer simply overwrites the frames it cannot read
  (~2/s, the "overwritten" count). Nothing queues, so latency does not grow.
- **"overwritten" counts only while the engine is reading.** The first run of
  this check reported 720 — every frame that arrived during the ~28 s cold model
  load. Frames that pile up with no active reader are not drops; the gateway now
  counts a frame only if the consumer read one within the last second.
- **Server cost 0.64 ms/frame** (parse + JPEG decode + rotate + letterbox to
  1280×720) against a 5 ms budget. The fixture is small (28 KB JPEGs); a
  960×540 camera frame is ~2× the pixels, still well inside the budget.
- **Loss detection 2.1 s.** `StreamCapture` reads None once no fresh frame has
  arrived for its 2 s read timeout; the engine then pauses the routine with the
  clock rewound to the last frame, so the detection delay is not counted as
  hold time (hold 2.07 s before the loss → 2.17 s after resuming).
- **Ack RTT 0.3 ms** is loopback only; Wi-Fi/USB numbers come with the real
  phone in phase 3.
- **Set scores are meaningless here** (a still photo never moves): this check
  covers transport, pairing, pause/resume and the routine lifecycle, not
  scoring accuracy.
