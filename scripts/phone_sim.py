"""Phone simulator: stream frames to the mobile gateway over protocol v1, the way
the Android thin client will. The stand-in for the phone in every test and
benchmark until the app exists.

    # terminal 1 — the server side (prints the pair URL)
    uv run python -m mobile --token demo
    # terminal 2 — the "phone"
    uv run python scripts/phone_sim.py ws://127.0.0.1:8765/v1/stream?token=demo
    uv run python scripts/phone_sim.py <url> --source webcam --rotate 90
    uv run python scripts/phone_sim.py <url> --source video --video clip.mp4 --fps 30
    uv run python scripts/phone_sim.py <url> --control start   # press ▶ from the "phone"

`--rotate N` simulates a phone whose sensor frame needs N° clockwise to be
upright (portrait phone = 90): the simulator sends the sideways sensor view plus
N in the header, and the server must turn it back upright.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mobile.sim import PhoneSimulator  # noqa: E402


def _size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("size must look like 960x540") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("size must be positive")
    return w, h


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="phone_sim.py", description="Simulate the KlaiSen Android thin client"
    )
    p.add_argument("url", help="pair URL, e.g. ws://127.0.0.1:8765/v1/stream?token=...")
    p.add_argument(
        "--source", choices=("synthetic", "webcam", "video"), default="synthetic"
    )
    p.add_argument("--video", type=Path, help="video file for --source video (loops)")
    p.add_argument("--device-index", type=int, default=0, help="webcam index")
    p.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--quality", type=int, default=70, help="JPEG quality 1-100")
    p.add_argument("--size", type=_size, default=(960, 540), help="sensor frame WxH")
    p.add_argument("--front", action="store_true", help="flag frames as front camera")
    p.add_argument(
        "--duration", type=float, help="seconds to stream (default: forever)"
    )
    p.add_argument("--device", default="phone-sim", help="device name sent in hello")
    p.add_argument(
        "--control",
        choices=("start", "pause", "resume"),
        help="send this control once connected (e.g. start the routine)",
    )
    p.add_argument(
        "--goodbye",
        action="store_true",
        help="end like the app's Disconnect button (default: a lost connection)",
    )
    p.add_argument(
        "--language", choices=("th", "en"), help="switch the coach's language first"
    )
    p.add_argument("--quiet", action="store_true", help="no per-second stats")
    args = p.parse_args(argv)
    if args.source == "video" and args.video is None:
        p.error("--source video needs --video PATH")
    return args


def _make_source(args):
    if args.source == "synthetic":
        return None  # PhoneSimulator's built-in pattern
    if args.source == "webcam":
        cap = cv2.VideoCapture(args.device_index)
        if not cap.isOpened():
            raise SystemExit(f"cannot open webcam {args.device_index}")
    else:
        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {args.video}")

    def read(_i):
        ok, frame = cap.read()
        if not ok and args.source == "video":
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop
            ok, frame = cap.read()
        return frame if ok else None

    return read


def main(argv=None) -> int:
    args = parse_args(argv)
    phase = {"value": None}

    def on_message(msg: dict) -> None:
        kind = msg.get("t")
        if kind == "state" and msg.get("phase") != phase["value"]:
            phase["value"] = msg.get("phase")
            print(
                f"[state] {msg.get('status')} · phase={phase['value']} "
                f"set={msg.get('set_index')}/{msg.get('sets_total')}"
            )
        elif kind == "event":
            print(f"[event] {msg.get('kind')}: {msg.get('message')}")
        elif kind == "error":
            print(f"[error] {msg.get('message')}")

    sim = PhoneSimulator(
        args.url,
        _make_source(args),
        device=args.device,
        rotation=args.rotate,
        fps=args.fps,
        quality=args.quality,
        size=args.size,
        front_camera=args.front,
        on_message=on_message,
    )
    stop = threading.Event()

    def on_connected(s: PhoneSimulator) -> None:
        print(f"[sim] connected to {args.url}")
        if args.language:
            s.send_control("language", args.language)
        if args.control:
            s.send_control(args.control)
            print(f"[sim] sent control: {args.control}")
        if not args.quiet:
            threading.Thread(target=_report, args=(s, stop), daemon=True).start()

    try:
        stats = sim.run(
            duration_s=args.duration,
            stop=stop,
            on_connected=on_connected,
            goodbye=args.goodbye,
        )
    except KeyboardInterrupt:
        stop.set()
        stats = sim.stats
    except OSError as exc:
        print(f"[sim] cannot connect: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # e.g. InvalidStatus 401 for a bad token
        print(f"[sim] connection refused: {exc}", file=sys.stderr)
        return 1
    p50 = stats.rtt_p50_ms
    rtt = f"{p50:.1f} ms" if p50 is not None else "—"
    print(
        f"[sim] done: sent {stats.sent} ({stats.fps:.1f} fps), acked {stats.acked}, "
        f"skipped {stats.skipped}, {stats.bytes / 1e6:.1f} MB, ack rtt p50 {rtt}"
    )
    if stats.close_code not in (None, 1000, 1001):
        print(
            f"[sim] server closed {stats.close_code}: {stats.close_reason}",
            file=sys.stderr,
        )
        return 2
    return 0


def _report(sim: PhoneSimulator, stop: threading.Event) -> None:
    last_sent, last_bytes, n_rtt = 0, 0, 0
    while not stop.wait(1.0):
        s = sim.stats
        recent = s.rtt_ms[n_rtt:]
        n_rtt = len(s.rtt_ms)
        rtt = f"{sorted(recent)[len(recent) // 2]:.1f} ms" if recent else "—"
        print(
            f"[sim] {s.sent - last_sent:3d} fps · {(s.bytes - last_bytes) * 8 / 1e6:5.1f} Mbit/s"
            f" · ack rtt {rtt} · skipped {s.skipped}"
        )
        last_sent, last_bytes = s.sent, s.bytes


if __name__ == "__main__":
    raise SystemExit(main())
