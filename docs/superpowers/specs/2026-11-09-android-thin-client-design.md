# Android Thin Client — Camera Streaming Design

**Date:** 2026-11-09
**Status:** Draft (pending review)
**Relates to:** `CLAUDE.md` → "Long-term direction: streaming server for mobile
client"; supersedes the off-the-shelf IP Webcam app path from
`2026-05-24-ip-webcam-capture-design.md` (that source stays as a fallback).
**Impl plan:** `docs/superpowers/plans/2026-11-09-android-thin-client.md`

## Goal

Replace the third-party *IP Webcam* app with our own Android **thin client**
that streams the phone camera into `PipelineEngine`, and (from phase 4 of the plan) shows the
user the routine state that the dashboard shows the audience: phase, countdown,
live score, Thai coach text, ▶/⏸.

"Thin" means the phone does **no inference**: it captures, encodes, sends, and
renders what the server pushes back. All pose / scoring / LLM / TTS stays on the
Mac. This is the first slice of the production shape (server + mobile client);
the dashboard keeps working unchanged as the audience view.

## Non-goals (this spec)

- On-device pose inference (see the RTMPose-compression thesis track — separate).
- Internet / NAT traversal, accounts, multi-user. LAN or USB only.
- iOS. The protocol is platform-neutral, but only Android is built.
- Replacing Streamlit. A headless entry point is a phase-4 stretch.

## Current state (what the client plugs into)

- Capture seam: `camera.build_capture(source, url, width, height, rotate)` →
  an object with `start()` / `read_latest(timeout)` / `read_latest_with_ts(timeout)`
  / `stop()`. `PipelineEngine._load()` builds it via `EngineDeps.make_capture`;
  `_loop()` dedups on the capture timestamp.
- `IPWebcamCapture` *pulls* MJPEG from the phone. Problems in practice: manual
  rotation guess (`ip_rotate=270`), the phone must be reachable as a server, no
  back-channel, third-party app UI.
- `_loop()` treats 2 s without a frame as fatal (`CAMERA_LOST` → `status=error`).
  Fine for a USB webcam, wrong for a phone on Wi-Fi.
- Public engine surface a gateway can consume: `snapshot()`, `events_since(seq)`,
  `begin_routine()` / `pause()` / `resume()`.
- Python env already has `websockets 16.0`, `uvicorn`, `starlette`, `tornado`
  (transitive). Mac LAN address at time of writing: `10.26.192.153` on `en0`
  (wired, 10/8 network — possibly a campus network with client isolation, see
  *Connectivity*).

## Decisions

| Decision | Choice | Why / rejected alternatives |
| --- | --- | --- |
| Direction | **Phone pushes** to the Mac (client → server) | Matches the production shape; no inbound port on the phone; the server owns pairing. |
| Transport | **WebSocket, one JPEG per binary message** | LAN bandwidth is cheap; the pipeline needs decoded frames anyway; cv2 JPEG decode is ~2 ms at 960×540. **WebRTC/H.264** (aiortc + PyAV) rejected for now: ICE/STUN setup, CPU H.264 decode in Python, harder drop-stale control — revisit for internet use (phase 5). **MJPEG over HTTP POST**: no back-channel. |
| Flow control | **Drop-stale on the phone**: skip a frame when the socket's outgoing queue already holds one | Same philosophy as `LLMWorker`/`TTSWorker`: stale frames are worse than no frames. No queue builds up on slow Wi-Fi. |
| Rotation | Phone sends CameraX `rotationDegrees` **per frame**; server rotates with the existing `camera.ip_webcam.rotate_frame` | Removes the manual 270° guess; survives the phone being turned. |
| Mirroring | Uplink frames are **never mirrored** (CameraX analysis frames are raw); only the phone's on-screen preview is mirrored for the front camera | Server sees what a webcam sees; left/right side cues keep their meaning. |
| Server library | `websockets` (asyncio) on a daemon thread, in a new `src/mobile/` package | Already installed, tiny, no ASGI app needed. Pin it as a direct dependency. |
| Server placement | **`mobile.MobileGateway`**, a process-wide singleton, separate from `engine/` and `webui/` | Uplink is consumed by the engine through a `StreamCapture` (capture seam); downlink is a *consumer* of `snapshot()` like the dashboard. Keeps `engine/` network-free and framework-free. |
| Pairing | Dashboard shows a **QR** of `ws://<lan-ip>:<port>/v1/stream?token=<128-bit>`; manual entry fallback; `adb reverse` for USB | Zero typing for the demo; token stops a stray device on the LAN from hijacking the slot. |
| Android stack | **Kotlin + Jetpack Compose + CameraX + OkHttp WebSocket + kotlinx.serialization**, single module | Native gives direct control of `ImageAnalysis` (KEEP_ONLY_LATEST, YUV access, fps range) — the core of a camera thin client. Flutter/React Native camera plugins add a copy + latency and hide those knobs. A browser `getUserMedia` page was considered (no install) but needs HTTPS with a trusted cert on the LAN. |
| Clients | **One active client**; a new authenticated connection replaces the old one | Matches the single-engine demo. |

## Architecture

```
 Android phone (thin client)                       Mac (server process = Streamlit today)
 ┌───────────────────────────────┐                 ┌──────────────────────────────────────────────┐
 │ CameraX                       │                 │ mobile.MobileGateway (daemon thread, asyncio) │
 │  ├ Preview ─► PreviewView     │                 │   ws://0.0.0.0:8765/v1/stream?token=…         │
 │  └ ImageAnalysis (YUV, latest)│   binary frames │   ├ uplink: header+JPEG → latest-frame slot ─┐ │
 │       │ FrameEncoder (JPEG)   │ ──────────────► │   ├ control msgs → engine.begin/pause/resume │ │
 │       ▼                       │                 │   └ downlink pump (10 Hz) ◄─ snapshot()      │ │
 │ StreamClient (OkHttp WS)      │ ◄────────────── │        state / ack / event JSON              │ │
 │       │ drop-stale gate       │   JSON messages │                                              │ │
 │       ▼                       │                 │ mobile.StreamCapture ◄───────────────────────┘ │
 │ StreamViewModel (StateFlow)   │                 │   start/read_latest_with_ts/stop + status()   │
 │       ▼                       │                 │        ▼  (decode, rotate, letterbox)          │
 │ Compose: Connect / Stream HUD │                 │ PipelineEngine._loop (unchanged per-frame path)│
 └───────────────────────────────┘                 │        ▼                                       │
                                                   │ EngineSnapshot / EventLog ─► webui (audience)  │
                                                   └──────────────────────────────────────────────┘
```

### Server: `src/mobile/`

```
src/mobile/
  __init__.py
  protocol.py   # PURE. FrameHeader pack/unpack, message dataclasses, state_message(snapshot) -> dict
  gateway.py    # MobileGateway: websockets server thread, auth, single client slot, latest frame,
                # downlink pump, control dispatch, link stats (fps, bytes/s, rtt)
  capture.py    # StreamCapture(gateway): the capture-seam adapter + status() for CameraStage
  pairing.py    # PURE-ish. LAN IP pick, token, pair URL, QR PNG bytes (segno)
  sim.py        # PhoneSimulator: protocol-v1 client used by scripts/phone_sim.py, tests, benchmarks
  __main__.py   # `python -m mobile` — preview phone frames in a cv2 window, no models (like `python -m camera`)
```

Rules (extend the CLAUDE.md module split):
- `mobile/` imports neither Streamlit nor any model. It may import `cv2`/`numpy`
  (like `camera/`) and `engine.state` types (read-only).
- `engine/` never imports `mobile.gateway`; it only sees a capture object built
  by `camera.build_capture("phone", …)` → `mobile.capture.StreamCapture`.
- The owner of the engine wires the downlink:
  `gateway.attach(snapshot_fn=engine.snapshot, events_fn=engine.events_since, controls=engine)`.
  Today the owner is `webui/runtime.get_engine`; in phase 5 a headless
  `server.py` does the same with no Streamlit.

**`MobileGateway`**
- `get_gateway(port=8765)` — idempotent process singleton (survives
  `release_engine()` → new engine; the bound port is never re-bound).
- Accepts `/v1/stream?token=…`. A bad/missing token is rejected **before** the
  upgrade with HTTP 401, an unknown path with HTTP 404 (OkHttp surfaces both as
  `onFailure` with the response code). A new valid client replaces the current
  one (close 4409 to the old). Protocol violations close with 4400 + a reason
  (no `hello` within 5 s, a frame before `hello`, a malformed header/JSON).
- On a binary frame: parse header, store `(jpeg_bytes, header, recv_monotonic)`
  in a one-slot latest buffer (overwrite = drop-stale), send `ack{seq}`.
  **Decode is lazy** — done by `StreamCapture` on read, so frames the engine
  never reads are never decoded.
- Downlink pump: every 100 ms, if a client and a `snapshot_fn` are attached and
  `snapshot.seq` changed, send `state`; forward selected `EventLog` kinds as
  `event`. Never blocks the engine (it only calls the lock-protected getters).
- Controls: `control{action}` → `controls.begin_routine()` / `pause()` /
  `resume()`; unknown actions are logged and ignored.

**`StreamCapture`** (drop-in for `WebcamCapture`)
- `start()`: ensure gateway running; returns immediately. Waiting for the phone
  is the engine's job (below), so the load step can show the QR + progress.
- `read_latest_with_ts(timeout)`: wait up to `timeout` for a slot; decode JPEG,
  `rotate_frame(header.rotation)`, letterbox to `(width, height)`; return
  `(frame, recv_ts)`. Same "ts advances only on a new frame" contract, so the
  engine's dedup keeps working.
- `connected` / `wait_for_client(timeout, abort)` / `status() -> dict`
  (`client`, `pair_url`, `uplink_fps`, `kbps`, `rtt_ms`, `last_frame_age_s`).
- `reconnectable = True` (class attribute) — tells the engine a gap is not fatal.
- Move `_letterbox` from `camera/ip_webcam.py` to `camera/frames.py` (with
  `rotate_frame`) so both sources share it.

### Engine changes (small, explicit)

1. `EngineConfig`: `source ∈ {"webcam","ip","phone"}`, `stream_port: int = 8765`,
   `phone_connect_timeout_s: float = 600`. `rotate` is ignored for `phone`.
2. `_load()` camera stage for `phone`: start capture (the gateway listens, the
   QR is on the dashboard) and leave the step at `loading · waiting for phone —
   scan the QR` while pose/LLM/TTS load; at the **end** of `_load()` poll
   `cap.wait_for_client(…)` in 0.25 s slices (so `_aborted()` still works) until
   the phone is there, then `ok · phone · <device>`. Pairing overlaps the model
   load instead of delaying it.
3. `_loop()` gap handling: if `getattr(cap, "reconnectable", False)` and no
   frame for 2 s → emit `CAMERA_LOST` once, **auto-pause** the routine clock
   (existing `pause()` path), keep looping; on the first new frame →
   `CAMERA_CONNECTED`, stay paused until ▶ (phone or dashboard). Non-reconnectable
   sources keep today's fatal behavior.
4. `CameraStage` gains `client: str | None`, `pair_url: str | None`,
   `usb_pair_url: str | None`, `link: dict` (uplink_fps/kbps/rtt_ms/overwritten/
   last_frame_age_s) filled from `cap.status()` (refreshed ≤ 2×/s).
   `FakeEngine` mirrors the new fields.

### Dashboard changes

- Control bar Source radio gains `phone`; URL + Rotate inputs are disabled for it.
- Panel 1 (camera), while `source=="phone"` and not connected: the pairing QR +
  the URL as text + "or USB: `adb reverse tcp:8765 tcp:8765`, then
  `ws://127.0.0.1:8765`". Once connected: the normal frame + a `📱 Pixel 8 ·
  28 fps · 1.4 MB/s · rtt 12 ms` caption.
- QR rendering: `pairing.qr_png(url)` returns PNG bytes → `st.image` (UI stays
  free of OpenCV; `segno` is pure Python).

### Wire protocol v1

Endpoint: `ws://<host>:<port>/v1/stream?token=<hex32>` (later `wss://`).

**Uplink binary message** = 24-byte little-endian header + JPEG bytes:

| Off | Type | Field | Notes |
| --- | --- | --- | --- |
| 0 | `u8[2]` | magic | `"KS"` |
| 2 | `u8` | version | `1` |
| 3 | `u8` | type | `0x01` = video frame |
| 4 | `u32` | seq | monotonic per connection |
| 8 | `u64` | capture_ts_us | phone `ImageInfo.timestamp` / 1000 (phone clock; echoed, never compared to Mac clock) |
| 16 | `u16` | width | encoded JPEG width |
| 18 | `u16` | height | encoded JPEG height |
| 20 | `u16` | rotation | 0/90/180/270, clockwise, to make the frame upright |
| 22 | `u8` | flags | bit0 front camera; others 0 |
| 23 | `u8` | reserved | 0 |

**Uplink JSON (text):**
- `{"t":"hello","v":1,"device":"Pixel 8","app":"0.1.0","camera":{"facing":"front","w":960,"h":540,"fps":30}}` — first message, required.
- `{"t":"control","action":"start"|"pause"|"resume"}`
- `{"t":"ping","id":17,"ts_us":…}`

**Downlink JSON (text):**
- `{"t":"welcome","v":1,"server":"klaisen","session":"…"}`
- `{"t":"ack","seq":1234}` — per frame received; phone derives uplink RTT and drop rate.
- `{"t":"pong","id":17,"ts_us":…}`
- `{"t":"error","message":"…"}` — non-fatal: a control with no engine attached,
  a control the engine rejected, a duplicate `hello`.
- `{"t":"state", …}` — projection of `EngineSnapshot` (phase 4): `status, phase,
  set_index, sets_total, side, countdown, hold_remaining_s, position_progress,
  paused, view_ok, in_target, measured_deg, target_deg, tolerance_deg,
  live_score, coach_text, pose_seq, capture_ts_us`. `capture_ts_us` is the
  header value of the frame the pose came from → phone computes glass-to-score
  latency on its own clock.
- `{"t":"pose","kps":[[x,y]…17],"scores":[…],"space":"uplink_norm"}` (phase 4,
  optional) — keypoints mapped back through letterbox + rotation into
  normalized coords of the *uplinked* frame so the phone can overlay them.
- `{"t":"event","kind":"countdown","message":"3"}` — forwarded cue events.
- Phase 5: binary type `0x02` = audio clip (mp3) for phone-side playback.

Contract tests: golden header bytes live in `tests/fixtures/mobile_protocol/`
and are asserted by **both** `pytest` and the Android JVM unit tests.

### Android app: `android/` (repo root, own Gradle build)

```
android/
  settings.gradle.kts · build.gradle.kts · gradle/libs.versions.toml · gradlew
  app/
    src/main/AndroidManifest.xml          CAMERA, INTERNET, ACCESS_NETWORK_STATE;
                                          cleartext only via res/xml/network_security_config.xml (debug)
    src/main/java/ai/klaisen/client/
      MainActivity.kt                     single activity, Compose, FLAG_KEEP_SCREEN_ON
      StreamViewModel.kt                  UiState StateFlow; owns CameraController + StreamClient
      camera/CameraController.kt          CameraX Preview + ImageAnalysis(STRATEGY_KEEP_ONLY_LATEST,
                                          YUV_420_888, target 960×540, AE fps range via Camera2Interop)
      camera/FrameEncoder.kt              YUV_420_888 → NV21 (reused buffers) → YuvImage.compressToJpeg(q≈70)
      net/Protocol.kt                     FrameHeader (ByteBuffer LE) + @Serializable messages
      net/StreamClient.kt                 OkHttp WebSocket: hello, drop-stale send gate
                                          (skip if queueSize() > 0 frames pending), ping, reconnect w/ backoff
      net/LinkStats.kt                    fps, kbps, ack RTT, drop %, glass-to-score
      pairing/QrPairing.kt                Google Code Scanner (no camera permission, Play-services UI)
      ui/ConnectScreen.kt                 scan QR / type URL / recent servers / "USB (adb reverse)" preset
      ui/StreamScreen.kt                  full-bleed PreviewView + HUD (phase 4) + ▶/⏸
      ui/SettingsSheet.kt                 camera facing, resolution, fps cap, JPEG quality
    src/test/…                            JVM tests: Protocol golden vectors, StreamClient gate logic
```

Threading: the analyzer runs on a single-thread executor (encode there, ~5–10 ms
for 960×540 on a mid-range phone) → `StreamClient.send()` (OkHttp writer
thread) → never the main thread. UI reads `StateFlow` only. Camera bound to the
activity lifecycle; leaving the screen closes the socket (no foreground service
in v1).

Defaults: rear camera on a tripod/stand is the expected setup (desk framing);
front camera selectable. 960×540 @ ≤30 fps, q70 ≈ 40–60 KB/frame ≈ 1.2–1.8 MB/s.
The server letterboxes to `EngineConfig.width/height` as today.

### Connectivity

1. **Same Wi-Fi / LAN** — QR with the Mac's LAN IP. macOS will prompt once to
   allow incoming connections for the Python binary.
2. **USB fallback (recommended for demos)** — `adb reverse tcp:8765 tcp:8765`;
   phone connects to `ws://127.0.0.1:8765/…`. Works on networks with client
   isolation (the Mac is on `10.26.x.x`, which may be such a network), needs no
   firewall change, and `adb` is already installed.
3. Phase 5: NSD/mDNS discovery (`_klaisen._tcp` via `zeroconf` on the Mac,
   `NsdManager` on Android) instead of QR.

### Performance targets

| Metric | Target | Measured how |
| --- | --- | --- |
| Uplink fps at the engine | ≥ 25 (keeps the README's 2D ≥ 25 FPS target) | `CameraStage.fps` |
| Glass-to-score latency | ≤ 150 ms p50 on LAN/USB | phone: `now − state.capture_ts_us` |
| Server per-frame overhead (recv + decode + rotate + letterbox) | ≤ 5 ms | `scripts/profile_pipeline.py --source phone-sim` |
| Phone CPU | sustained 10 min without thermal throttling to < 20 fps | Android Studio profiler |

### Security

128-bit random token per gateway start, embedded in the QR, required on
connect. Plain `ws://` on LAN/USB only; Android cleartext allowed only in the
debug build's network-security config. `wss://` + real auth belong with the
internet deployment, not here.

## Toolchain on this Mac (surveyed 2026-11-09)

| Tool | State |
| --- | --- |
| macOS 27.2, arm64, Homebrew 7.0, 3.2 TiB free | OK |
| `adb` 1.0.41 / 37.0.2 (Homebrew `android-platform-tools`) | **Installed**; no device attached yet |
| JDK | **Missing** — `/usr/bin/java` is the macOS stub ("Unable to locate a Java Runtime") |
| Android SDK (`~/Library/Android/sdk`, `sdkmanager`, `avdmanager`, `emulator`) | **Missing** |
| Android Studio | **Missing** |
| Gradle / Kotlin compiler | **Missing** globally (fine — the project uses the Gradle wrapper; Kotlin comes via the Gradle plugin) |
| Node 24 (mise), Rust stable, Python 3.12–3.14 | Installed (not needed for the native app) |
| `~/.android`, `~/.gradle` | Absent — no Android build has ever run here |

**Installed in phase 0 (2026-11-09)** — see the plan's phase 0 for paths:
Android Studio 2026.2.2.9 "Rabbit 2 patch 1" (bundled JBR = **OpenJDK 25.0.4**,
used as `JAVA_HOME`), SDK at `~/Library/Android/sdk` (cmdline-tools 23.0,
platform-tools 37.0.1, build-tools 37.0.0, platforms android-37.0 + android-36,
emulator 37.2.13, Android 16 Play arm64 image, AVD `klaisen_api36`). Homebrew's
`android-platform-tools` / `android-commandlinetools` were removed so there is a
single `adb` / `sdkmanager`. Verified build stack: **Gradle 9.9.0 wrapper +
AGP 9.5.1 (built-in Kotlin — do not apply `org.jetbrains.kotlin.android`) +
Compose compiler plugin 2.4.21 + Compose BOM 2026.09.00, `compileSdk = 37`**.
Note: `sdkmanager` now prints a deprecation notice pointing to the new
`android` CLI (`android sdk …`); it still works.

## Open questions

1. **Audio sink** — keep TTS on the Mac speakers (audience hears it) or also/
   instead play on the phone? Proposed: Mac only until phase 5, then a
   `audio_sink: host|phone|both` config.
2. **HUD scope** — is the phone purely a camera (phase 3 is the end), or the
   user's primary screen (phase 4 HUD)? Proposed: build phase 4; it is the
   production direction and costs little once `state` exists.
3. **Test phone** — model / Android version decides `minSdk` (proposed 26) and
   whether Google Code Scanner (Play services) is available.
