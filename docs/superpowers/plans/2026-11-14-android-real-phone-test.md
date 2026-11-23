# Android thin client — real-phone test plan (step 3.6)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to run this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Steps tagged **[user]** need a person holding / standing in front of the phone; **[agent]** steps are commands run on the Mac.

**Goal:** Prove the KlaiSen app on the real Xiaomi 13T Pro replaces the IP Webcam app: a real neck-stretch routine is scored from the phone camera at ≥ 25 fps at the engine over both USB (`adb reverse`) and Wi-Fi (QR), survives a link loss, and holds up for 10 minutes without thermal throttling.

**Architecture:** Two small enabling pieces, then a staircase of tests. Each step adds one variable: install → raw stream without models (`python -m mobile`) → real pipeline over USB (scripted harness) → real pipeline over Wi-Fi via the dashboard (the user's actual flow) → robustness matrix → 10-minute soak. A failure at one step is diagnosed there before moving up.

**Tech Stack:** adb (platform-tools in `~/Library/Android/sdk`), `src/mobile/` gateway + `StreamCapture`, `PipelineEngine(source="phone")`, Streamlit dashboard, the `android/` debug APK.

**Spec:** `docs/superpowers/specs/2026-11-09-android-thin-client-design.md` (Connectivity, Performance targets, Security). Parent plan: `docs/superpowers/plans/2026-11-09-android-thin-client.md` §3.6 and the Risks table.

## Global Constraints

- Exit for 3.6 (parent plan, verbatim): *a real routine scored from the phone camera, ≥ 25 fps at the engine, both USB and Wi-Fi paths; the IP Webcam app is no longer needed.*
- Perf targets (spec): engine uplink fps **≥ 25** (`CameraStage.fps`); server recv+decode+rotate+letterbox **≤ 5 ms**; phone sustains **10 min without throttling to < 20 fps**. Glass-to-score ≤ 150 ms p50 is measured in phase 4.3, not here.
- Default stream settings under test: **960×540, 30 fps cap, JPEG q70, back camera**, unless a step says otherwise.
- Port **8765**; pair URL `ws://<host>:8765/v1/stream?token=<32 hex>`; USB host is `127.0.0.1` after `adb reverse tcp:8765 tcp:8765`.
- Uplink frames are **never mirrored**; the server turns them upright from the per-frame `rotation`.
- Never pipe `./gradlew` output in the Bash tool (redirect to a file). Never `wait` on a backgrounded process.
- Run on branch `feat/android-thin-client`. The Mac is currently on `192.168.0.x` (`en0` = 192.168.0.106; macOS firewall off). The phone must be on the **same SSID**, 5 GHz preferred.

## Review Focus

Device-specific things the emulator could not exercise. Each one has a check in the task named:

1. **HyperOS YUV strides.** The camera HAL pads rows (e.g. row stride 1024 for 960 px) and may use a chroma pixel stride of 2 → green/purple tint or sheared image. *Expect:* a clean, correctly coloured snapshot at SD, QHD and HD. → Task 3 steps 4–5.
2. **Sensor orientation.** The back sensor is mounted at 90°, the front at 270°. *Expect:* upright frames with the phone in portrait **and** landscape, both cameras; the front camera is not mirrored, so a raised right hand appears on the image's *left*, like a webcam. → Task 3 step 6.
3. **adb reverse is lost when the cable is replugged or adb restarts.** *Expect:* the app shows *Reconnecting…* (not *Stopped*), and once `adb reverse` is re-applied it resumes on its own. The harness re-applies it. → Task 4 step 5.
4. **HyperOS power management.** Screen dim/lock, the app going to the background and Wi-Fi power-save can stall or kill the socket. *Expect:* keep-screen-on holds for the whole routine; backgrounding → server `CAMERA_LOST` + auto-pause, foregrounding → stream resumes; no ANR/crash in logcat. → Task 6 steps 3–4.
5. **Thermal throttling on a long session.** *Expect:* uplink ≥ 20 fps for every 30 s window over 10 min, no growing memory, battery temp recorded. → Task 7.

---

### Task 1: Phone visible to adb [user + agent]

**Files:** none.

- [ ] **Step 1 [user]:** On the phone: *Settings → About phone →* tap **OS version** 7×; *Settings → Additional settings → Developer options →* **USB debugging** ON, **Install via USB** ON (may ask for a Mi account / SIM). Replug the cable, accept *Allow USB debugging?* with *Always allow from this computer*.
- [ ] **Step 2 [agent]:** `adb devices -l` → Expected: one line `<serial> device … model:23078PND5G` (or similar), **not** `unauthorized`/empty.
- [ ] **Step 3 [agent]:** Record the device facts for the report: `adb shell getprop ro.product.model`, `ro.build.version.release`, `ro.build.version.sdk`, `ro.mi.os.version.name`, `ro.soc.model`; and `adb shell dumpsys media.camera | grep -E "Camera ID|Facing|Orientation"` (sensor orientations, should read back 90 / front 270).

### Task 2: Enablers — `mobile.adb` helper + phone stats log line [agent]

Makes the device steps scriptable and gives the phone-side numbers (encode time, skipped frames) the server cannot see.

**Files:**
- Create: `src/mobile/adb.py`
- Test: `tests/mobile/test_adb.py`
- Modify: `android/app/src/main/java/ai/klaisen/client/StreamViewModel.kt` (stats log), `android/app/src/main/java/ai/klaisen/client/net/LinkLogic.kt` (`LinkStats.logLine()`)
- Test: `android/app/src/test/java/ai/klaisen/client/net/LinkLogicTest.kt`

**Interfaces:**
- Produces: `class AdbPhone(serial: str | None = None, adb: str = "adb", run: Callable[[list[str], float], subprocess.CompletedProcess] = _run)` with
  `devices() -> list[tuple[str, str]]` (serial, state), `ready() -> bool` (exactly one `device`, or the given serial is `device`), `install(apk: Path) -> None` (`install -r`), `grant_camera() -> None`, `reverse(port: int = 8765) -> None`, `reverse_list() -> list[str]`, `launch(pair_url: str) -> None` (`am start -n ai.klaisen.client/.MainActivity --es pair_url <url>`), `force_stop() -> None`, `wifi(enabled: bool) -> None` (`cmd wifi set-wifi-enabled enabled|disabled`), `battery_temp_c() -> float | None` (from `dumpsys battery` `temperature: 345` → 34.5), `thermal_status() -> int | None` (`dumpsys thermalservice` `Thermal Status: N`), `pss_kb() -> int | None` (`dumpsys meminfo ai.klaisen.client` TOTAL PSS), `stats_lines(since: str | None) -> list[str]` (`logcat -d -s KlaiSen/stats`), `crashes() -> list[str]` (`logcat -d -b crash`). Every call goes `[adb, "-s", serial, …]` when a serial is set. Raise `AdbError(cmd, stderr)` on a non-zero exit.
- Produces (Kotlin): `fun LinkStats.logLine(state: LinkState, encodeMsAvg: Double, size: String, rotation: Int): String` → `"fps=29.8 mbps=5.4 rtt=6 skipped=3 sent=1790 encode_ms=7.2 size=960x540 rot=90"`; `StreamViewModel` logs it with `Log.i("KlaiSen/stats", …)` every 5 s while streaming.

- [ ] **Step 1: Write the failing tests** in `tests/mobile/test_adb.py` with a fake `run` that records argv and returns canned stdout:
  `test_devices_parses_states` (`"List of devices attached\nPZEM…\tdevice usb:1-1\nX\tunauthorized\n"` → `[("PZEM…","device"),("X","unauthorized")]`), `test_ready_needs_exactly_one_device`, `test_serial_is_passed_to_every_call` (argv starts `["adb","-s","PZEM…"]`), `test_launch_builds_am_start` (argv ends `["shell","am","start","-n","ai.klaisen.client/.MainActivity","--es","pair_url","ws://127.0.0.1:8765/v1/stream?token=ab"]`), `test_battery_temp_parses_tenths` (`"  temperature: 345\n"` → `34.5`), `test_thermal_status_parses` (`"Thermal Status: 2"` → `2`), `test_pss_parses_total` (`"TOTAL PSS:   152345"` → `152345`), `test_missing_fields_return_none`, `test_nonzero_exit_raises_adb_error`.
- [ ] **Step 2:** `uv run pytest tests/mobile/test_adb.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement `src/mobile/adb.py` (stdlib only: `subprocess`, `re`, `shutil.which` to default `adb` to `$ANDROID_HOME/platform-tools/adb` when not on PATH).
- [ ] **Step 4:** `uv run pytest tests/mobile -q` → all pass (98 + 9).
- [ ] **Step 5:** Add `LinkLogicTest.logLineFormatsStats` (asserts the exact string above for fps 29.8, mbps 5.42, rtt 6, skipped 3, sent 1790, encode 7.24, "960x540", 90). Run `cd android && ./gradlew testDebugUnitTest > /tmp/…/gradle.log 2>&1` → FAIL, implement `logLine` + the 5 s log in `StreamViewModel` (time `FrameEncoder.encode` with `SystemClock.elapsedRealtimeNanos`, keep a running mean reset each log), re-run → 26 pass; `./gradlew assembleDebug` with no warnings.
- [ ] **Step 6: Commit** — `git add src/mobile/adb.py tests/mobile/test_adb.py android/app/src && git commit -m "feat(mobile): adb helper + phone-side stats log for device tests"`.

### Task 3: Install + raw stream without models (USB) [agent + user]

Isolates the camera/encoder/rotation on real hardware from the pipeline. Server: `python -m mobile` only.

**Files:** none (results go to the report in Task 8).

- [ ] **Step 1 [agent]:** `adb install -r android/app/build/outputs/apk/debug/app-debug.apk` → `Success`. **[user]** if HyperOS shows an *Install via USB* confirmation, tap *Install* within ~10 s. Then `adb shell pm grant ai.klaisen.client android.permission.CAMERA` and `adb reverse tcp:8765 tcp:8765`; `adb reverse --list` shows the rule.
- [ ] **Step 2 [agent]:** Start `uv run python -m mobile --token demo --no-window --snapshot <scratchpad>/phone_sd.jpg --duration 30 > <scratchpad>/mobile.log 2>&1` in the background, then `adb shell am start -n ai.klaisen.client/.MainActivity --es pair_url "ws://127.0.0.1:8765/v1/stream?token=demo"`.
- [ ] **Step 3 [agent]:** Read `mobile.log`. **Pass:** device name `Xiaomi 23078PND5G` (or the model), uplink **≥ 28 fps** steady, kbps ≈ 4–7 Mbit/s, `overwritten` low, 0 decode failures; `adb logcat -d -s KlaiSen/stats` shows `skipped` ≈ 0 and `encode_ms` < 25. `adb logcat -d -b crash` is empty.
- [ ] **Step 4 [user + agent]:** Phone upright in portrait on the stand, pointed at a person. Open the snapshot. **Pass:** person upright, colours natural (no green/purple cast, no diagonal shear, no stripe at the right edge), not mirrored.
- [ ] **Step 5 [user + agent]:** In the app's *Camera settings* (Disconnect first) repeat steps 2–4 at **QHD** and **HD**, snapshot each (`phone_qhd.jpg`, `phone_hd.jpg`). **Pass:** same as step 4 at each size; record fps + Mbit/s per size (HD may fall below 30; ≥ 25 is still a pass at HD only if Wi-Fi isn't involved).
- [ ] **Step 6 [user + agent]:** Back to SD. Rotate the phone to **landscape** while streaming, snapshot; switch to the **front** camera, raise the **right** hand, snapshot. **Pass:** both upright; with the front camera the raised hand is on the image's **left** (unmirrored = webcam view).

### Task 4: Real routine over USB — scripted harness [agent + user]

**Files:**
- Create: `scripts/phone_device_check.py`

**Interfaces:**
- Consumes: `AdbPhone` (Task 2), `PipelineEngine`, `EngineConfig(source="phone", stream_port, routine=RoutineConfig(hold_s), phone_connect_timeout_s)`, `get_gateway(port).attach(engine.snapshot, engine.events_since, engine)`, `gw.usb_pair_url` / `gw.pair_url` / `gw.stats()`, `shutdown_gateway()`.
- Produces: CLI `uv run python scripts/phone_device_check.py --path usb|wifi [--hold-s 25] [--audio] [--outage force-stop|cable|wifi|none] [--soak-min 0] [--serial S] [--no-score-checks] [--output report.md]`; exit 0 = all checks passed. Writes a per-0.5 s CSV (`t, phase, engine_fps, pose_ms, uplink_fps, kbps, rtt_ms, overwritten, decode_failures`) next to the report.

Same check pattern as `scripts/phone_e2e_check.py` (copy its 15-line `Check` and `wait` helpers; don't refactor that script). Flow: start the engine; `--path usb` → `adb.reverse()` + `adb.launch(gw.usb_pair_url)`; `--path wifi` → print `gw.pair_url` + `qr_terminal` and wait for the user to scan. Wait for `ready` → print a 5 s "get into position" countdown → `engine.begin_routine()` (no dashboard in this run). Mid-hold of set 2 → apply the outage → assert `CAMERA_LOST` + paused + clock frozen → restore (`launch` again / re-`reverse` after `adb wait-for-device` / `wifi(True)`) → assert `CAMERA_CONNECTED` → `engine.resume()` → run to `finished`. At the end sample `adb.stats_lines()`, `adb.crashes()`, `battery_temp_c()`.

- [ ] **Step 1 [agent]:** Write the script; dry-run it against the emulator (`klaisen_api36`, `--hold-s 5 --outage force-stop`) → exit 0. (The emulator's camera has no person, so skip the score checks with `--no-score-checks` there only.)
- [ ] **Step 2 [user]:** Seat yourself as for the dashboard demo (upper body + head in frame, phone ~1 m away at face height, portrait, back camera, room lit from the front).
- [ ] **Step 3 [agent]:** `uv run python scripts/phone_device_check.py --path usb --hold-s 25 --audio --outage force-stop --output docs/perf/2026-11-14-phone-device.md`.
- [ ] **Step 4 [user]:** Follow the spoken cues: do a **real** left / right / left / right tilt in sets 1–4.
  **Pass (script checks):** engine ready with the phone; reached HOLD; **engine fps p50 ≥ 25 during holds**; force-stop → `CAMERA_LOST`, paused, `status == "running"`, clock frozen within 0.5 s; relaunch → `CAMERA_CONNECTED`, hold resumes within 1 s of where it stopped; routine `finished`; 4 × `set_complete`; every set has `in_target_ms > 0` and a non-zero score (record `set_scores`; a sideways or garbled stream fails here because pose never finds the shoulders); `pose.view_ok` true for > 80 % of hold samples; no crash in logcat. Mirroring is **not** caught by scores (`head_lateral_tilt_2d` is mirror-invariant), which is why Task 3 step 6 checks it by eye.
- [ ] **Step 5 [agent + user]:** Cable outage: re-run with `--hold-s 10 --outage cable`; at the prompt **[user] unplug the USB cable for ~5 s, replug**. **Pass:** `CAMERA_LOST` → auto-pause; the app shows *Reconnecting…* (not *Stopped*); the script's `adb wait-for-device` + `reverse()` restores the stream without touching the phone; `CAMERA_CONNECTED`; routine finishes.

### Task 5: Real routine over Wi-Fi via the dashboard — the user's flow [user + agent]

No scripting on the phone side: this is exactly what the user will do at a demo.

**Files:** none.

- [ ] **Step 1 [agent]:** `adb reverse --remove-all` (so USB can't quietly carry the stream); start `uv run python main.py` in the background (log to the scratchpad); confirm http://localhost:8501 is up.
- [ ] **Step 2 [user]:** Phone on the Mac's Wi-Fi (same SSID; check the Mac IP shown on the QR is `192.168.0.106`). Dashboard → Camera **phone** → the camera panel shows the pairing QR while models load. In the app tap **Scan the QR on the dashboard** → *Connect to 192.168.0.106*.
- [ ] **Step 3 [agent]:** Read the Log page / engine log. **Pass:** the camera panel switches from the QR to live video; the caption names the phone; the camera load step's detail names the device; **camera fps ≥ 25** in panel 1. RTT in the app's pill < 30 ms.
- [ ] **Step 4 [user]:** ▶ Start in the dashboard, do the full 4 × 25 s routine. **Pass:** summary reached with 4 scored sets, Thai cues spoken, live LLM nudges appear, the app's routine line shows phase/set progress (downlink works).
- [ ] **Step 5 [user]:** Wi-Fi outage: during a hold, turn the phone's Wi-Fi off for ~5 s, then on. **Pass:** dashboard caption *stream lost — routine paused*, `CAMERA_LOST` in the Log page; app shows *Reconnecting…* then *Streaming* on its own; dashboard ▶ resumes; routine finishes.
- [ ] **Step 6 [user]:** Stop → Start in the dashboard (engine rebuild). **Pass:** the phone stays connected (gateway singleton); no rescan needed. Then restart Streamlit itself → new token → the app shows *Stopped* with a "token rejected / rescan" message (no retry loop); rescanning the new QR connects.
- [ ] **Step 7 [agent]:** If Wi-Fi fps < 25 while USB passed: record `kbps`, `rtt`, phone `skipped` from logcat; retry at q60 and at 24 fps cap; note which passes. (The exit needs ≥ 25 on Wi-Fi at *some* documented setting; the default changes only if q70/30 can't do it.)

### Task 6: Robustness matrix (no models) [agent + user]

Server: `python -m mobile --token demo --no-window` over USB. Each row is a pass/fail line in the report.

- [ ] **Step 1 — wrong token:** launch with `token=deadbeef…` → app shows *Stopped* with the rejection message; server log shows HTTP 401; no reconnect attempts in logcat over 20 s.
- [ ] **Step 2 — server down then up:** start the app first with no server → *Reconnecting…*, backoff spacing grows to ~8 s in logcat; start the server → streaming within one backoff period.
- [ ] **Step 3 — background / foreground [user]:** press Home for 10 s, return. **Pass:** server sees the client drop (camera released, no stale frames), app reconnects and streams on return; no crash.
- [ ] **Step 4 — screen [user]:** leave the phone idle 3 min while streaming → screen stays on, fps unchanged. Press the power button (lock) → treated like Step 3.
- [ ] **Step 5 — takeover:** while the phone streams, run `uv run python scripts/phone_sim.py "ws://127.0.0.1:8765/v1/stream?token=demo" --duration 5` → the phone shows *Stopped* with "another device took over" (close 4409) and does **not** fight back.
- [ ] **Step 6 — settings sweep:** fps cap 15 / 24 / 30 → server uplink ≈ 15 / 24 / 29–30; q50 vs q90 → Mbit/s roughly 0.6× / 1.8× of q70.

### Task 7: 10-minute soak over Wi-Fi [agent + user]

- [ ] **Step 1 [user]:** Phone on the stand, plugged in for charging (the realistic demo setup); someone sitting in frame for part of the time is fine.
- [ ] **Step 2 [agent]:** `uv run python scripts/phone_device_check.py --path wifi --soak-min 10 --outage none --output docs/perf/2026-11-14-phone-soak.md` (soak mode: loops the routine continuously; samples `uplink_fps` each 0.5 s and `battery_temp_c` / `thermal_status` / `pss_kb` every 30 s).
- [ ] **Step 3: Pass:** every 30 s window has uplink fps ≥ 20 (spec), p50 ≥ 25; `thermal_status` ≤ 2 (moderate); PSS growth < 50 MB from minute 1 to minute 10; no crash; engine never left `running`. Record peak battery temperature.

### Task 8: Record results and close 3.6 [agent]

**Files:**
- Create: `docs/perf/2026-11-14-phone-device.md` (written by Task 4; extend by hand with the Task 3 / 5 / 6 / 7 tables and the device facts from Task 1)
- Modify: `docs/superpowers/plans/2026-11-09-android-thin-client.md` (§3.6 → `[x]` + a **Result** paragraph like Phases 1–2; Risks: thermal row → measured), `CLAUDE.md` (command line for `scripts/phone_device_check.py`; perf note pointing at the new doc; test count +9 → 539, `tests/mobile` 107), `tests/README.md` (`test_adb`).

- [ ] **Step 1:** Fill the report: device facts; per-resolution fps/Mbit/s; USB vs Wi-Fi engine fps p50, RTT, set scores; outage detect/recover times; robustness matrix pass/fail; soak curve (fps + temp per minute, as a table).
- [ ] **Step 2:** `uv run pytest -k "not smoke" -q` → all pass; `uv run ruff check src/mobile scripts/phone_device_check.py tests/mobile` → clean; `cd android && ./gradlew testDebugUnitTest assembleDebug` (to a log file) → BUILD SUCCESSFUL.
- [ ] **Step 3: Commit** — `git add docs/perf/2026-11-14-phone-*.md docs/superpowers/plans/ CLAUDE.md tests/README.md scripts/phone_device_check.py && git commit -m "test(android): phase 3.6 — real-phone run on Xiaomi 13T Pro (USB + Wi-Fi)"`.

## If something fails

| Symptom | First thing to check |
| --- | --- |
| `adb devices` empty / `unauthorized` | Task 1 settings; revoke authorisations in Developer options and replug. |
| `INSTALL_FAILED_USER_RESTRICTED` | *Install via USB* off, or the on-phone confirmation timed out. |
| Tinted / sheared snapshot | `Nv21.pack` stride handling — dump the plane strides once (`Log.i`) and add that layout as an `Nv21Test` case. |
| Sideways frames | header `rotation` vs `imageInfo.rotationDegrees`; `OrientationEventListener` → `targetRotation`. |
| USB OK, Wi-Fi never connects | phone on another SSID/band, or the router isolates clients (AP isolation) → use USB; `nc -vz 192.168.0.106 8765` from another LAN device. |
| Wi-Fi connects, fps < 25 | phone `skipped` high = link-bound (lower q / fps); `encode_ms` > 30 = phone-bound (lower resolution). |
| Scores ~0 but the stream looks fine | framing (shoulders cut off → `view_ok` false), then lighting (keypoint scores < 0.3). |
