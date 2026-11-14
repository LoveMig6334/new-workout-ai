"""Standalone gateway preview — confirm a phone (or `scripts/phone_sim.py`) can
stream to this machine before wiring it into the pose pipeline. No models load.

    uv run python -m mobile                     # random token, port 8765, window
    uv run python -m mobile --token demo        # fixed token (handy with phone_sim)
    uv run python -m mobile --no-window --duration 10 --snapshot /tmp/frame.jpg

Prints the Wi-Fi pair URL (+ QR) and the USB variant (`adb reverse`), then shows
the upright frames with live link stats. Keys: q / Esc to quit. The cv2 GUI
calls live only here (same rule as `python -m camera`), never in the pipeline.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from mobile.capture import StreamCapture
from mobile.gateway import MobileGateway
from mobile.pairing import DEFAULT_PORT, adb_reverse_command, qr_terminal


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m mobile",
        description="Run the mobile gateway and preview frames from the phone",
    )
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--host", default="0.0.0.0", help="interface to bind (default: all)")
    p.add_argument("--token", help="pairing token (default: random per run)")
    p.add_argument("--width", type=int, help="letterbox frames to this width")
    p.add_argument("--height", type=int, help="letterbox frames to this height")
    p.add_argument("--no-window", action="store_true", help="headless: stats only")
    p.add_argument("--no-qr", action="store_true", help="do not print the QR code")
    p.add_argument("--snapshot", type=Path, help="save the first received frame here")
    p.add_argument("--duration", type=float, help="exit after this many seconds")
    args = p.parse_args(argv)
    if (args.width is None) != (args.height is None):
        p.error("--width and --height go together")
    return args


def _overlay(frame, lines: list[str]):
    out = frame.copy()
    for i, text in enumerate(lines):
        y = 28 + i * 26
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out


def main(argv=None) -> int:
    args = _parse_args(argv)
    gw = MobileGateway(args.port, host=args.host, token=args.token)
    try:
        gw.start()
    except RuntimeError as exc:
        print(f"[mobile] {exc}", file=sys.stderr)
        return 1
    cap = StreamCapture(gw, width=args.width, height=args.height)
    cap.start()

    print(f"[mobile] listening on {args.host}:{gw.port}")
    print(f"[mobile] Wi-Fi : {gw.pair_url}")
    print(f"[mobile] USB   : {adb_reverse_command(gw.port)}  then  {gw.usb_pair_url}")
    if not args.no_qr:
        print(qr_terminal(gw.pair_url))

    win = "KlaiSen phone preview"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_start = time.monotonic()
    last_report = t_start
    last_wait_msg = 0.0
    last_ts = None
    reads = 0
    saved = False
    lines: list[str] = []
    try:
        while args.duration is None or time.monotonic() - t_start < args.duration:
            result = cap.read_latest_with_ts(timeout=0.5)
            now = time.monotonic()
            if result is None:
                if now - last_wait_msg > 5.0:
                    last_wait_msg = now
                    state = (
                        "phone connected, no frames"
                        if gw.connected
                        else "waiting for phone"
                    )
                    print(f"[mobile] {state} ...")
                if not args.no_window and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                continue
            frame, ts = result
            if ts != last_ts:
                last_ts = ts
                reads += 1
                if args.snapshot is not None and not saved:
                    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.snapshot), frame)
                    saved = True
                    print(
                        f"[mobile] saved first frame {frame.shape[1]}x{frame.shape[0]} "
                        f"-> {args.snapshot}"
                    )
            if now - last_report >= 1.0:
                s = gw.stats()
                read_fps = reads / (now - last_report)
                reads, last_report = 0, now
                rtt = f"{s['rtt_ms']:.0f} ms" if s["rtt_ms"] else "—"
                lines = [
                    f"{s['device']}  {frame.shape[1]}x{frame.shape[0]}",
                    f"uplink {s['uplink_fps']:.0f} fps  read {read_fps:.0f} fps",
                    f"{s['kbps'] / 1000:.1f} Mbit/s  rtt {rtt}  dropped {s['overwritten']}",
                ]
                print("[mobile] " + " · ".join(lines))
            if not args.no_window:
                cv2.imshow(win, _overlay(frame, lines))
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.stop()
        gw.close()
        if not args.no_window:
            cv2.destroyAllWindows()
    if args.snapshot is not None and not saved:
        print("[mobile] no frame received; nothing saved", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
