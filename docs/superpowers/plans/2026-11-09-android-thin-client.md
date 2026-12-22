# Android Thin Client — Implementation Plan

**Spec:** `docs/superpowers/specs/2026-11-09-android-thin-client-design.md`
**Date:** 2026-11-09

Ordering principle: the **server side is built and tested first against a
Python phone simulator**, so the Android app lands on a protocol that already
works end to end. Every phase ends in something demoable.

---

## Phase 0 — Toolchain ✅ done 2026-11-09

| Component | Version | Path |
| --- | --- | --- |
| Android Studio | 2026.2.2.9 (Rabbit 2 patch 1) | `/Applications/Android Studio.app` (launcher `/opt/homebrew/bin/studio`) |
| JDK (Studio JBR) = `JAVA_HOME` | OpenJDK 25.0.4 | `/Applications/Android Studio.app/Contents/jbr/Contents/Home` |
| Android SDK = `ANDROID_HOME` | — | `~/Library/Android/sdk` |
| cmdline-tools (`sdkmanager`, `avdmanager`) | 23.0 | `$ANDROID_HOME/cmdline-tools/latest/bin` |
| platform-tools (`adb`, `fastboot`) | 37.0.1 | `$ANDROID_HOME/platform-tools` |
| build-tools | 37.0.0 | `$ANDROID_HOME/build-tools/37.0.0` |
| platforms | android-37.0, android-36 | `$ANDROID_HOME/platforms/` |
| emulator | 37.2.13 | `$ANDROID_HOME/emulator` |
| system image | android-36 google_apis_playstore arm64-v8a | `$ANDROID_HOME/system-images/android-36/…` |
| AVD | `klaisen_api36` (Pixel 8, Android 16) | `~/.android/avd/klaisen_api36.avd` |
| Gradle (wrapper only, no global install) | 9.9.0 | `~/.gradle/wrapper/dists/` |

- [x] **0.1** Android Studio (Homebrew cask) + SDK packages via `sdkmanager --sdk_root=~/Library/Android/sdk`, licenses accepted.
- [x] **0.2** `~/.zshrc` exports `ANDROID_HOME`, `JAVA_HOME` and puts platform-tools,
      cmdline-tools, emulator and `$JAVA_HOME/bin` on PATH. Homebrew
      `android-platform-tools` + `android-commandlinetools` uninstalled (single `adb`).
- [ ] **0.3** Physical phone: Developer options → USB debugging → `adb devices -l`.
      *Pending — no phone attached yet.* Emulator AVD created and boots (~8 s).
- [x] **0.4** Smoke Compose app (scratch, not committed): Gradle 9.9.0 + AGP 9.5.1
      (built-in Kotlin) + Compose plugin 2.4.21 + BOM 2026.09.00, `compileSdk 37`,
      `minSdk 26` → `assembleDebug` in 30 s → installed and rendered on the emulator.
- Gotcha: piping `./gradlew` output (`| tail`) hangs the shell because the Gradle
  daemon inherits the pipe; redirect to a file instead.

**Re-verified 2026-11-14:**
- Tools resolve to the SDK/JBR paths above in both a fresh interactive zsh and
  the agent shell; no Homebrew `adb`/`sdkmanager` left; Studio still 2026.2.2.9.
- AGP 9.5.1 pulled `build-tools;36.0.0` on its own during the first build
  (its default) — expected, keep it.
- Every library phase 3 needs compiles, dexes and launches crash-free at
  `minSdk 26` / `compileSdk 37` with no warnings: CameraX 1.6.2
  (core/camera2/lifecycle/view), OkHttp 5.5.1, kotlinx-serialization-json 1.13.0
  (+ `org.jetbrains.kotlin.plugin.serialization` 2.4.21), coroutines 1.11.0,
  lifecycle-viewmodel-compose 2.11.0, DataStore prefs 1.3.0, Play
  `play-services-code-scanner` 16.1.0, JUnit 4.13.2. Debug APK 18 MB.
- JVM unit test (`testDebugUnitTest`) can read a fixture **outside** the Gradle
  project via a relative path — the shared-golden-vector plan for 3.2 works.
- Emulator: Play services 25.08.34 present (Google Code Scanner usable);
  2 emulated cameras.
- `adb reverse tcp:8765 tcp:8765` verified: a socket opened on the device to
  `127.0.0.1:8765` reached a server on the Mac and got its reply back.
- Still open: **0.3 physical phone**. Phase 1 needs no phone; `segno` is not
  installed and `websockets` 16.0 is only transitive — both are added in 1.3.

## Phase 1 — Server ingest (Python only; no phone needed) ✅ done 2026-11-14

- [x] **1.1 Protocol (pure)** — `src/mobile/protocol.py`: `FrameHeader`
      (`pack()` / `unpack()` with `struct` `"<2sBBIQHHHBB"`, magic/version
      validation), message dataclasses, `state_message(snapshot) -> dict`.
      Golden vectors → `tests/fixtures/mobile_protocol/frame_header_v1.bin` (+ `.json`).
      Tests: `tests/mobile/test_protocol.py` (round-trip, bad magic, bad version,
      truncated, golden bytes, `state_message` against `EngineSnapshot.empty()`
      and a populated snapshot).
- [x] **1.2 Shared frame ops** — move `_letterbox` (+ `rotate_frame`) to
      `src/camera/frames.py`; `ip_webcam.py` re-imports. Existing tests stay green.
- [x] **1.3 Pairing** — `src/mobile/pairing.py`: `lan_ip()` (UDP-connect trick,
      fallback 127.0.0.1), `new_token()`, `pair_url(host, port, token)`,
      `qr_png(url) -> bytes`. Add `segno` + `websockets` as direct deps
      (`uv add segno websockets`). Tests: URL shape, QR decodes (round-trip via
      `cv2.QRCodeDetector`).
- [x] **1.4 Gateway** — `src/mobile/gateway.py`: `MobileGateway` (asyncio
      `websockets.serve` on a daemon thread, `get_gateway(port)` singleton,
      token auth 4401, replace-old-client 4409, `hello` required first, one-slot
      latest frame, `ack`, `ping/pong`, link stats, `attach(snapshot_fn,
      events_fn, controls)`, 10 Hz downlink pump, `close()`).
      Tests (`tests/mobile/test_gateway.py`, real socket on an ephemeral port,
      a `websockets` client in the test): auth reject, hello handshake, frame →
      slot → ack, newer frame overwrites older, second client replaces first,
      control → fake controls called, state pushed only on `seq` change.
- [x] **1.5 StreamCapture** — `src/mobile/capture.py` per spec (lazy decode,
      rotate from header, letterbox, `wait_for_client`, `status()`,
      `reconnectable=True`); `camera.build_capture("phone", …)` branch.
      Tests: drop-in contract (same as `IPWebcamCapture` tests: ts advances only
      on new frames, timeout → None), rotation applied, letterbox size.
- [x] **1.6 Phone simulator** — `scripts/phone_sim.py --url ws://… [--video f.mp4 | --webcam] [--rotate 90] [--fps 30]`:
      speaks protocol v1 from Python. This is the stand-in for the Android app
      in every later test and benchmark.
- [x] **1.7 Standalone preview** — `uv run python -m mobile --port 8765`: prints
      the pair URL + QR (terminal), shows received frames in a cv2 window with
      link stats. (cv2 GUI allowed here only — same rule as `python -m camera`.)
- **Exit:** `phone_sim.py` → `python -m mobile` shows upright frames at ≥ 25 fps;
      `uv run pytest tests/mobile` green.

**Result (2026-11-14):** exit met. Two processes, `python -m mobile --token demo
--width 1280 --height 720` + `phone_sim.py --rotate 90 --fps 30 --size 960x540
--duration 10`: 300/300 frames sent and acked, uplink and read both 29–31 fps,
0 dropped, ack RTT p50 0.2 ms (loopback), ~2.6 Mbit/s; the saved frame is
upright and pillarboxed into 1280×720. Server per-frame cost (parse + JPEG
decode + rotate + letterbox, 960×540 → 1280×720): p50 1.5 ms on the synthetic
pattern (11 KB JPEGs — real camera frames are larger; measure in 2.7).
`tests/mobile`: 97 tests; full suite 507 passed (`-k "not smoke"`).

Deviations from the spec, now written back into it:
- Bad token → **HTTP 401 before the upgrade** (not close 4401); unknown path → 404.
- New downlink `{"t":"error"}` for non-fatal problems (control with no engine, …).
- The simulator logic lives in `src/mobile/sim.py` (importable by tests and
  benchmarks); `scripts/phone_sim.py` is the CLI over it.
- `build_capture()` gained `port=`; `camera.letterbox` is now public
  (`camera.ip_webcam._letterbox` remains as an alias for existing callers).

## Phase 2 — Engine + dashboard wiring ✅ done 2026-11-14

- [x] **2.1 EngineConfig** — `source="phone"`, `stream_port`,
      `phone_connect_timeout_s`; `validate()`; `default_deps._capture` passes
      the port. Tests in `tests/engine/test_engine.py`.
- [x] **2.2 Wait-for-client load step** — `_load()` polls
      `wait_for_client` in ≤ 0.25 s slices, honors `_aborted()`, step detail
      `waiting for phone — scan the QR` → `ok · <device>`; timeout →
      `EngineStartupError` with a hint (same Wi-Fi? try `adb reverse`).
- [x] **2.3 Reconnect tolerance** — `_loop()`: reconnectable gap → one
      `CAMERA_LOST`, auto-pause, keep looping; frames back → `CAMERA_CONNECTED`,
      stay paused. Non-reconnectable sources unchanged (existing test must still
      pass). Tests with a fake capture that goes silent then resumes.
- [x] **2.4 CameraStage fields** — `client`, `pair_url`, `link`; filled from
      `cap.status()` when present; `FakeEngine` gains a `phone` mode that
      publishes a pair URL then a fake client.
- [x] **2.5 Gateway attach** — `webui/runtime.get_engine` attaches the gateway
      downlink to the new engine when `source=="phone"`; `release_engine()`
      detaches (gateway itself stays up).
- [x] **2.6 Dashboard** — Source radio `phone`; panel 1 pairing view (QR via
      `pairing.qr_png`, URL text, USB hint) while unconnected; link caption when
      connected. Tests in `tests/webui/test_video_panel.py` against `FakeEngine`.
      Check `test_fragment_containers` still passes.
- [x] **2.7 Perf check** — `scripts/profile_pipeline.py` gains
      `--source phone-sim`; record recv+decode+rotate+letterbox ms and engine
      fps in `docs/perf/2026-11-xx-phone-stream.md`.
- **Exit:** full 4-set routine runs in the dashboard with `phone_sim.py` as the
      camera; pulling the sim mid-hold pauses the routine and resuming works.

**Result (2026-11-14):** exit met on the REAL pipeline with
`scripts/phone_e2e_check.py` (RTMPose/CoreML, local-mtp 9B, VoxCPM2 muted; the
"phone" streams a person photo sideways with rotation 90): ▶ from the phone
started the routine; killing the phone mid-hold was detected in 2.1 s and
auto-paused (status stayed `running`, hold clock 2.07 → 2.10 s across a 3 s
outage); the reconnected phone's ▶ resumed it and all 4 sets finished; the phone
received 463 `state` messages. Engine 28 fps from a 30 fps uplink, RTMPose
23 ms, server decode 0.64 ms/frame. Numbers: `docs/perf/2026-11-14-phone-stream.md`.
Suite: 530 tests (525 pass with `-k "not smoke"`).

Deviations from the plan:
- **Pairing overlaps the model load.** The gateway starts at the camera step
  (QR shown at once) and the engine waits for the phone only at the *end* of
  `_load()`, instead of blocking the model load on the phone.
- **2.7 measured with a new `scripts/phone_e2e_check.py`** (real engine + gateway
  + simulator, scripted loss/resume) rather than a `--source phone-sim` flag on
  `profile_pipeline.py`, whose image-loop harness has no engine or routine.
- The gateway's `overwritten` count now counts only while a consumer is
  actively reading (the first e2e run reported 720 "drops" that were really the
  frames that arrived during the cold model load).
- `CameraStage` also carries `usb_pair_url`; the dashboard caption says
  "stream lost — routine paused" during a gap (last image kept).
- `FakeEngine(source="phone")` shows the QR for 3 s, then a fake "Pixel 8 (fake)"
  connects — rehearse with `WORKOUT_UI_ENGINE=fake`, Camera = phone, ▶ Start.

## Phase 3 — Android MVP: camera → server (3.1–3.5 ✅ 2026-11-14; 3.6 waiting for the phone)

- [x] **3.1 Project skeleton** — `android/` Gradle project (Kotlin, Compose,
      version catalog, minSdk 26, current targetSdk), package `ai.klaisen.client`,
      debug-only `network_security_config.xml` allowing cleartext. Add
      `android/.gitignore` (`.gradle/`, `build/`, `local.properties`, `*.apk`).
- [x] **3.2 Protocol.kt** — `FrameHeader` (`ByteBuffer.order(LITTLE_ENDIAN)`),
      `@Serializable` messages. JVM unit test reads the shared golden fixture
      (`../tests/fixtures/mobile_protocol/`) — same bytes as pytest.
- [x] **3.3 CameraController + FrameEncoder** — CameraX Preview +
      ImageAnalysis (KEEP_ONLY_LATEST, YUV_420_888, 960×540, fps cap via
      `Camera2Interop` AE target range); NV21 conversion with reused buffers,
      handling row/pixel stride; `rotationDegrees` → header; never mirror.
      Unit test the stride-aware NV21 packer on synthetic planes.
- [x] **3.4 StreamClient** — OkHttp WebSocket; `hello` → wait `welcome`;
      drop-stale gate (`queueSize()` threshold); ack-based RTT; ping 1 Hz;
      reconnect with exponential backoff (0.5 → 8 s); exposes
      `StateFlow<LinkState>`. Unit test the gate + backoff with a fake socket.
- [x] **3.5 UI** — ConnectScreen (Google Code Scanner QR, manual URL, "USB"
      preset `ws://127.0.0.1:8765`, recent servers in DataStore), StreamScreen
      (full-bleed preview, connection pill with fps/kbps/rtt), Settings sheet.
      Camera permission flow. Keep-screen-on.
- [x] **3.6 On-device run** (user-confirmed working 2026-11-22) — `adb reverse tcp:8765 tcp:8765`, run the real
      routine from the phone; then same over Wi-Fi via QR.
      Test plan: `docs/superpowers/plans/2026-11-14-android-real-phone-test.md`.
- **Exit:** a real routine scored from the phone camera, ≥ 25 fps at the engine,
      both USB and Wi-Fi paths; the IP Webcam app is no longer needed.

**Progress (2026-11-14):** `android/` builds (`./gradlew assembleDebug`, no
warnings); 25 JVM unit tests pass (`ProtocolTest` reads the same golden header
bytes as pytest, `Nv21Test` covers padded rows / interleaved chroma / luma pixel
stride, `LinkLogicTest` covers the send gate, backoff, fps throttle, close
policy, link stats and pairing-URL parsing). On the Android 16 emulator
(emulated back camera) over `adb reverse` to `python -m mobile`: the app streams
28–31 fps at ~5.5 Mbit/s, frames arrive **upright** (portrait UI, physical
rotation in the header), colours match the preview once auto-exposure settles
(the very first frame is pale — AE warm-up, not a conversion bug), and after the
server restarts the app reconnects on its own and resumes streaming.
**3.6 is open:** the test phone (Xiaomi 13T Pro) is on USB but not yet visible
to adb — USB debugging + "Install via USB" need enabling on the phone.

Deviations from the plan:
- **fps cap = software throttle** before encoding (`FpsThrottle`), not a
  Camera2Interop AE range — the interop API is experimental and fixed ranges
  like 24–24 are not supported on every device.
- **USB = a toggle, not a fixed preset**: the pairing token changes per gateway
  start, so the app scans the QR once and the toggle rewrites the host to
  127.0.0.1 (keeping port + token).
- **No app-level 1 Hz ping**: RTT comes from frame acks; liveness from the
  server's 2 s pings plus OkHttp's 5 s `pingInterval`.
- **Debug launch extra** for scripted checks:
  `adb shell am start -n ai.klaisen.client/.MainActivity --es pair_url ws://…`
  (only when the camera permission is already granted).
- UI locked to portrait; the stream still follows the phone's physical
  orientation (`OrientationEventListener` → `ImageAnalysis.targetRotation`).
- Cleartext `ws://` only in the debug build (`src/debug/` manifest overlay +
  network-security config), as the spec says.

## Phase 4 — Thin-client HUD (≈ 2 days)

- [x] **4.1** Downlink `state` + `event` consumption → HUD overlay: phase,
      countdown (big 3·2·1), hold progress ring, live score, in-target color,
      Thai coach text (Noto Sans Thai), "rotate to face the camera" banner on
      `view_ok=false`.
- [x] **4.2** ▶ / ⏸ on the phone → `control` messages; the dashboard and the
      phone stay consistent (both read the same engine state).
- [x] **4.3** Glass-to-score latency in the connection pill (spec target ≤ 150 ms p50).
- [x] **4.4** Optional `pose` downlink + skeleton overlay on the preview (server
      maps keypoints back through letterbox + rotation; pure function + tests).
- **Exit:** the user can run the whole routine looking only at the phone.

**Progress (2026-11-22):** 4.1–4.3 implemented app-side only — the server already
sent `state` / `event` and accepted `control` (phase 2). `net/Hud.kt` is a pure
`Hud.from(StateMessage?)` (phase/set line in Thai, big 3·2·1, hold ring = elapsed
/ total with ceil(remaining) s, positioning %, in-target tone, live score +
"measured · เป้า target ±tol", rotate banner on `view_ok=false` during
positioning/hold, coach text while running, summary card) plus `cueFor(event)`
(set result / calibration toasts) and `GlassToScore` (p50 of
`now − capture_ts_us`, picking the REALTIME or UPTIME clock CameraX stamped
with); 18 `HudTest` cases. ▶/⏸ follows the dashboard's rule
(ready → start, running → pause/resume). Compose layer: `ui/HudOverlay.kt`,
sized to read at ~1 m. Verified on the Xiaomi 13T Pro over USB against a
`FakeEngine`-backed gateway: every phase renders (screenshots in the session).
Not yet verified: a ▶/⏸ **tap** on the device (HyperOS blocks `adb input`), and
the g2s number (FakeEngine never reads uplink frames, so no `capture_ts_us`
comes back — needs the real engine).
Fixed on the way: `FpsThrottle` is now a token bucket — the min-gap rule
dropped ~10 % of the 13T Pro's bursty 30 fps analysis frames at a 30 fps cap
(uplink 26.5 → 29.8 fps, same scene, phone stats log).

**Result (2026-11-22, real pipeline, Xiaomi 13T Pro over USB, front camera
1280×720):** a full 4-set routine started with ▶ **tapped on the phone**,
scored by RTMPose + local-mtp 9B + VoxCPM2; glass-to-score **134–159 ms**
(spec ≤ 150 ms p50 — at the edge); the rig sits on the face/shoulders and the
neck guide (tolerance wedge + dashed target line + nose ring) turns green in
target; **26/26 coach clips played on the phone, 0 on the Mac**.
4.4 + the guide: server-side `mobile/rig.py` (`pose_message`, `neck_guide`),
phone-side `rig/RigGeometry.kt` (quarter-turn analysis→preview, front mirror,
FIT_CENTER) + `ui/RigOverlay.kt`; Preview now uses the analysis aspect ratio
(CameraX's default 4:3 preview showed more than the 16:9 uplink).
**Guide accuracy grading (2026-11-23):** the guide is graded, not just
pass/fail. `rig.guide_level` compares the baseline-relative measured tilt with
the target (±35°, tolerance 10° — the exercise's own `JointTarget`):
|error| ≤ 5° (½ tolerance, `GOOD_FRACTION`) → `good`/green, ≤ 10° → `near`/
yellow, otherwise or unmeasured → `off`/red. The pose message adds
`good_lo`/`good_hi` (inner band), `current` (the measured head line),
`level`, `error_deg`, `target_deg`, `good_deg` (all optional on the phone, so
an older server still parses). The phone draws the yellow tolerance zone with
the green band inside, a white dashed target line, the measured line + ring in
the level colour and a "เอียงอีก N°" / "เกินมา N°" / "ตรงเป้า" pill. The
whole-screen frame (`HudTone`) still follows the engine's in-target flag.
Only the hold is graded: in the countdown the guide is `level: "neutral"` and
drawn white with no hint. **Clean view** (long-press the stream screen, or
`am start … --ez clean true`): camera + skeleton + guide only — no HUD text, no
hint pill, system bars hidden — for screenshots (`fig/screenshot/clean/`).
Bugs found on the device: a scripted cold start sent hello/flags from
DataStore *defaults* (back camera, 960×540 — so `FLAG_FRONT_CAMERA` was 0 and
the rig was un-mirrored); `connect()` now awaits the saved settings.
**Open:** engine fps was 16–19 during this run (uplink 30, `overwritten`
1428/3138) vs 28 in the phase-2 run, which used 960×540 from the simulator
with VoxCPM muted — not yet attributed (HD uplink, live TTS + LLM on the same
Mac are the suspects; the new downlink work is a 17-point transform at 15 Hz).
The scripted `onNewIntent` path (pair_url to an already-running app) still
does not connect — cold start only.

## Phase 5 — Stretch (pick per need)

- [x] Audio on the phone (binary type `0x02` = 16-byte `AudioHeader` + WAV; `engine.set_audio_sink`; `MediaPlayer` queue, not Media3).
- [ ] NSD discovery (`zeroconf` ↔ `NsdManager`) instead of QR.
- [ ] Headless entry point `server.py` (engine + gateway, no Streamlit) — the
      production shape from CLAUDE.md.
- [ ] WebRTC/H.264 transport evaluation for internet use (aiortc), behind the
      same `StreamCapture` seam.

## Docs to update as phases land

- `CLAUDE.md`: commands (`python -m mobile`, `scripts/phone_sim.py`, Android
  build/install), architecture (gateway as a consumer; `source=phone`), threading
  model (gateway thread = 5th daemon thread), test counts (+ `tests/mobile`).
- `tests/README.md`: new `tests/mobile/` section.

## Risks

| Risk | Mitigation |
| --- | --- |
| Campus/corporate Wi-Fi blocks phone→Mac (client isolation) | `adb reverse` USB path is first-class, not an afterthought. |
| Gateway thread + JPEG decode steal GIL from the engine loop | Lazy decode only for frames the engine reads; decode is in C (releases GIL); measure in 2.7 against the GC-stall baseline. |
| YUV stride bugs → garbled frames on some phones | Stride-aware packer with unit tests; `python -m mobile` preview to eyeball each new device. |
| Thermal throttling on long sessions | 960×540 default, fps cap, q70; measure 10-min run in 3.6. |
| Engine rebuilt by the dashboard while the phone is connected | Gateway is a process singleton independent of engine lifetime; phone stays connected across `release_engine()`. |
