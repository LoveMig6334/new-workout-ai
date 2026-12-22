"""End-to-end check of the phone source on the REAL pipeline (Phase 2 exit).

Runs `PipelineEngine(source="phone")` with the real Pose2D / local-mtp LLM /
TTS, attaches the mobile gateway the way the dashboard does, and drives it with
the Python phone simulator streaming a still photo of a person (sent sideways
with rotation=90, like a portrait phone). Then it:

  1. presses ▶ from the "phone" (gateway control → engine.begin_routine)
  2. kills the phone mid-hold of set 1 → expects CAMERA_LOST + auto-pause,
     status still "running", the routine clock frozen
  3. reconnects and presses ▶ from the phone (resume) → the routine finishes
     all sets
  4. disconnects like the app's button → expects the pairing screen and a new,
     empty session; pairs again → ready without reloading the models
and reports link + pipeline timings (fps, pose ms, server decode ms, ack RTT).

    uv run python scripts/phone_e2e_check.py                    # 4 sets x 5 s, silent
    uv run python scripts/phone_e2e_check.py --hold-s 25 --audio
    uv run python scripts/phone_e2e_check.py --output docs/perf/2026-11-14-phone-stream.md

Needs the models (`scripts/download_models.py`) and starts `local-mtp 9b` if it
is not running. Exit code 0 = every check passed.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from camera.frames import letterbox, rotate_frame  # noqa: E402
from engine.engine import EngineConfig, PipelineEngine, default_deps  # noqa: E402
from mobile.gateway import get_gateway, shutdown_gateway  # noqa: E402
from mobile.protocol import decode_frame  # noqa: E402
from mobile.sim import PhoneSimulator  # noqa: E402
from routine import RoutineConfig  # noqa: E402

DEFAULT_IMAGE = PROJECT_ROOT / "tests" / "fixtures" / "neck_stretch_left.jpg"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    p.add_argument("--hold-s", type=float, default=5.0, help="hold per set (app: 25)")
    p.add_argument(
        "--port", type=int, default=8799, help="gateway port (not the app's)"
    )
    p.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=90)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--outage-s", type=float, default=3.0)
    p.add_argument("--audio", action="store_true", help="play the Thai cues aloud")
    p.add_argument("--output", type=Path, help="also write the report (markdown)")
    return p.parse_args(argv)


class Check:
    def __init__(self):
        self.rows: list[tuple[bool, str, str]] = []

    def __call__(self, ok: bool, name: str, detail: str = "") -> bool:
        self.rows.append((bool(ok), name, detail))
        print(
            f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else "")
        )
        return ok

    @property
    def ok(self) -> bool:
        return all(r[0] for r in self.rows)


def wait(pred, timeout: float, step: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


def decode_cost_ms(sim: PhoneSimulator, upright: np.ndarray, n: int = 60) -> float:
    """Server-side cost per frame on the real photo: parse + JPEG decode +
    rotate + letterbox to the engine's 1280x720 (what StreamCapture does)."""
    msgs = [sim.encode(upright, i + 1) for i in range(n)]
    ts = []
    for m in msgs * 3:
        t = time.perf_counter()
        h, jpg = decode_frame(m)
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        letterbox(rotate_frame(img, h.rotation), 1280, 720)
        ts.append((time.perf_counter() - t) * 1000.0)
    return statistics.median(ts)


def main(argv=None) -> int:
    args = parse_args(argv)
    photo = cv2.imread(str(args.image))
    if photo is None:
        print(f"cannot read {args.image}", file=sys.stderr)
        return 1

    routine = RoutineConfig(hold_s=args.hold_s)
    cfg = EngineConfig(
        source="phone",
        stream_port=args.port,
        routine=routine,
        runs_dir=Path(tempfile.mkdtemp(prefix="phone-e2e-")),
        phone_connect_timeout_s=60.0,
    )
    deps = default_deps()
    if not args.audio:
        deps = replace(deps, audio_player=lambda audio, suffix: None)
    engine = PipelineEngine(cfg, deps=deps)
    check = Check()
    samples: list[tuple[float, float]] = []  # (camera fps, pose ms) during holds
    stats: dict = {}
    try:
        t_load = time.monotonic()
        engine.start()
        gw = get_gateway(args.port)
        gw.attach(engine.snapshot, engine.events_since, engine)
        url = gw.usb_pair_url
        print(f"[e2e] engine loading; gateway {url}")

        size = (photo.shape[1], photo.shape[0])
        if args.rotate in (90, 270):
            size = (size[1], size[0])  # sensor frame is the sideways view
        size = (min(960, size[0]), round(min(960, size[0]) * size[1] / size[0]))

        def make_sim():
            return PhoneSimulator(
                url,
                lambda i: photo,
                rotation=args.rotate,
                fps=args.fps,
                size=size,
                device="e2e-sim",
            )

        stop1 = threading.Event()
        sim1 = make_sim()
        t1 = threading.Thread(target=sim1.run, kwargs={"stop": stop1}, daemon=True)
        t1.start()

        print("[e2e] 1. load + pair")
        ready = wait(lambda: engine.snapshot().status in ("ready", "error"), 240)
        snap = engine.snapshot()
        check(
            ready and snap.status == "ready",
            "engine ready with the phone connected",
            f"{time.monotonic() - t_load:.1f} s; {snap.error or ''}".strip("; "),
        )
        if snap.status != "ready":
            return 1
        cam_step = next(s for s in snap.loading if s.name == "camera")
        check(
            "e2e-sim" in cam_step.detail, "camera step names the phone", cam_step.detail
        )

        print("[e2e] 2. ▶ from the phone, then kill the phone mid-hold")
        sim1.send_control("start")
        check(
            wait(lambda: engine.snapshot().routine.phase == "hold", 30),
            "phone ▶ started the routine and reached HOLD",
        )
        snap = engine.snapshot()
        check(
            snap.camera.client == "e2e-sim" and snap.camera.fps > 0,
            "snapshot carries the phone + live fps",
            f"{snap.camera.frame_w}x{snap.camera.frame_h} @ {snap.camera.fps:.0f} fps",
        )
        t_end = time.monotonic() + min(2.0, args.hold_s / 2)
        while time.monotonic() < t_end:
            s = engine.snapshot()
            samples.append((s.camera.fps, s.pose.infer_ms))
            time.sleep(0.1)
        stats["gateway"] = gw.stats()
        stats["sim_rtt_p50"] = sim1.stats.rtt_p50_ms
        before = engine.snapshot().routine.hold_elapsed_s
        t_kill = time.monotonic()
        stop1.set()
        t1.join(timeout=5)
        lost = wait(lambda: not engine.snapshot().camera.connected, 10)
        detect_s = time.monotonic() - t_kill
        snap = engine.snapshot()
        check(
            lost and snap.status == "running" and snap.routine.paused,
            "phone loss → paused, not an error",
            f"detected in {detect_s:.1f} s",
        )
        time.sleep(args.outage_s)
        frozen = engine.snapshot().routine.hold_elapsed_s
        check(
            abs(frozen - before) < 0.5,
            "routine clock frozen during the outage",
            f"hold {before:.2f} s → {frozen:.2f} s",
        )
        kinds = [e.kind for e in engine.events_since(0)]
        check("camera_lost" in kinds, "CAMERA_LOST event logged")

        print("[e2e] 3. reconnect, ▶ resume from the phone, finish")
        stop2 = threading.Event()
        sim2 = make_sim()

        def on_connected(s: PhoneSimulator) -> None:
            wait(lambda: engine.snapshot().camera.connected, 10)
            s.send_control("resume")

        t2 = threading.Thread(
            target=sim2.run,
            kwargs={"stop": stop2, "on_connected": on_connected, "goodbye": True},
            daemon=True,
        )
        t2.start()
        check(wait(lambda: engine.snapshot().camera.connected, 15), "phone reconnected")
        check(
            wait(lambda: not engine.snapshot().routine.paused, 10),
            "phone ▶ resumed the routine",
        )
        after = engine.snapshot().routine.hold_elapsed_s
        check(
            abs(after - before) < 1.0,
            "hold resumed where it stopped",
            f"{before:.2f} s → {after:.2f} s",
        )
        while engine.snapshot().status == "running":
            s = engine.snapshot()
            if s.routine.phase == "hold":
                samples.append((s.camera.fps, s.pose.infer_ms))
            time.sleep(0.1)
            if time.monotonic() - t_kill > 60 + routine.sets * (args.hold_s + 10):
                break
        snap = engine.snapshot()
        check(snap.status == "finished", "routine finished", snap.status)
        kinds = [e.kind for e in engine.events_since(0)]
        check(
            kinds.count("set_complete") == routine.sets,
            f"all {routine.sets} sets completed",
            f"scores {list(snap.scoring.set_scores)}",
        )
        check(
            "camera_connected" in kinds[kinds.index("camera_lost") :],
            "CAMERA_CONNECTED after the loss",
        )
        states = [m for m in sim2.messages if m.get("t") == "state"]
        check(
            bool(states) and states[-1]["status"] == "finished",
            "phone received state updates over the downlink",
            f"{len(states)} state msgs; last phase {states[-1]['phase'] if states else '—'}",
        )

        print("[e2e] 4. disconnect on the phone → QR screen, then pair again")
        first_session = engine.session().session_id
        t_bye = time.monotonic()
        stop2.set()
        t2.join(timeout=5)
        back = wait(lambda: engine.snapshot().status == "loading", 10)
        snap = engine.snapshot()
        check(
            back and snap.camera.client is None and snap.camera.frame_seq == 0,
            "Disconnect → back to the pairing screen",
            f"{time.monotonic() - t_bye:.1f} s",
        )
        check(
            engine.session().session_id != first_session
            and not snap.scoring.set_scores
            and snap.routine.t0 is None,
            "the next session starts empty",
        )
        stop3 = threading.Event()
        sim3 = make_sim()
        t3 = threading.Thread(target=sim3.run, kwargs={"stop": stop3}, daemon=True)
        t_pair = time.monotonic()
        t3.start()
        check(
            wait(lambda: engine.snapshot().status == "ready", 10),
            "pairing again is ready without reloading",
            f"{time.monotonic() - t_pair:.1f} s",
        )
        check(wait(lambda: engine.snapshot().camera.fps > 0, 5), "and streams video")
        stop3.set()
        t3.join(timeout=5)

        fps = [f for f, _ in samples if f > 0]
        pose_ms = [m for _, m in samples if m > 0]
        stats.update(
            engine_fps_p50=statistics.median(fps) if fps else 0.0,
            pose_ms_p50=statistics.median(pose_ms) if pose_ms else 0.0,
            decode_ms_p50=decode_cost_ms(sim2, photo),
            jpeg_kb=statistics.mean(len(sim2.encode(photo, 1)) for _ in range(3))
            / 1024,
            detect_s=detect_s,
            frame=f"{size[0]}x{size[1]} sensor, rotation {args.rotate}",
        )
        check(
            stats["engine_fps_p50"] >= 25,
            "engine fps ≥ 25 during holds",
            f"{stats['engine_fps_p50']:.1f}",
        )
        check(
            stats["decode_ms_p50"] <= 5.0,
            "server decode+rotate+letterbox ≤ 5 ms",
            f"{stats['decode_ms_p50']:.2f} ms",
        )
    finally:
        engine.stop()
        shutdown_gateway()

    report = _report(args, stats, check)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
        print(f"[e2e] report written to {args.output}")
    return 0 if check.ok else 2


def _report(args, stats: dict, check: Check) -> str:
    g = stats.get("gateway", {})
    lines = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Uplink frame | {stats.get('frame', '—')}, JPEG q70 ≈ {stats.get('jpeg_kb', 0):.0f} KB |",
        f"| Uplink at the gateway | {g.get('uplink_fps', 0):.0f} fps, {g.get('kbps', 0) / 1000:.1f} Mbit/s, {g.get('overwritten', 0)} overwritten |",
        f"| Engine camera fps (holds, p50) | {stats.get('engine_fps_p50', 0):.1f} |",
        f"| RTMPose infer (p50) | {stats.get('pose_ms_p50', 0):.1f} ms |",
        f"| Server parse+decode+rotate+letterbox (p50) | {stats.get('decode_ms_p50', 0):.2f} ms |",
        f"| Ack RTT (sim, p50, loopback) | {stats.get('sim_rtt_p50') or 0:.1f} ms |",
        f"| Phone loss detected after | {stats.get('detect_s', 0):.1f} s |",
        "",
        "| Check | Result |",
        "| --- | --- |",
        *[
            f"| {name} | {'PASS' if ok else 'FAIL'}{' — ' + d if d else ''} |"
            for ok, name, d in check.rows
        ],
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
