"""Capture a live demo for slides: the phone (adb over USB) + the dashboard
(the Chrome window showing it), every N seconds, with matching timestamps.

    uv run python scripts/capture_demo.py                      # until Ctrl-C
    uv run python scripts/capture_demo.py --duration 180       # one neck-stretch round
    uv run python scripts/capture_demo.py --tap-start 8        # also press ▶ on the phone after 8 s
    uv run --with playwright python scripts/capture_demo.py --dashboard headless --start --until-finished 4
        # dashboard from its own headless session (any Space), press ▶ Start, stop after the summary

Output (default fig/screenshot/demo_<YYYYmmdd_HHMMSS>/):
    phone/<t>.jpg (--png for lossless)  dashboard/<t>.jpg  pair/<t>.jpg (dashboard | phone)  index.csv

Read-only: it only takes screenshots (`adb exec-out screencap`, macOS
`screencapture -l <window>`); it never touches the engine (--tap-start only
presses the phone's ▶). The dashboard window is captured only while it is on
screen — macOS cannot capture a window on another Space; those ticks log
`dash=MISS` and the phone shot is still kept. A phone
standing upside down needs `adb shell wm user-rotation lock 2` first so its UI
and preview are upright (see android/app/src/main/AndroidManifest.xml).
"""

from __future__ import annotations

import argparse
import csv
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Lists normal windows (on any Space) as "<id>\t<owner>\t<title>" (CoreGraphics;
# needs the terminal's Screen Recording permission for titles).
_WINLIST_SWIFT = r"""
import CoreGraphics
let list = CGWindowListCopyWindowInfo([.optionAll], kCGNullWindowID) as! [[String: Any]]
for w in list {
  if (w[kCGWindowLayer as String] as? Int ?? -1) != 0 { continue }
  let n = w[kCGWindowNumber as String] as? Int ?? 0
  let o = w[kCGWindowOwnerName as String] as? String ?? ""
  let t = w[kCGWindowName as String] as? String ?? ""
  print("\(n)\t\(o)\t\(t)")
}
"""


def find_window(title: str) -> int | None:
    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as f:
        f.write(_WINLIST_SWIFT)
    out = subprocess.run(
        ["swift", f.name], capture_output=True, text=True, timeout=60
    ).stdout
    Path(f.name).unlink(missing_ok=True)
    for line in out.splitlines():
        wid, name = line.split("\t")[0], line.split("\t")[-1]
        if title in name:
            return int(wid)
    return None


def grab_phone(serial: str | None) -> np.ndarray:
    """Raw screencap (RGBA, ~0.8 s over USB 2) — PNG-encoding on the phone is ~2x slower."""
    cmd = ["adb"] + (["-s", serial] if serial else []) + ["exec-out", "screencap"]
    raw = subprocess.run(cmd, capture_output=True, timeout=10, check=True).stdout
    w, h = struct.unpack("<2I", raw[:8])
    rgba = np.frombuffer(raw[16 : 16 + w * h * 4], np.uint8).reshape(h, w, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def grab_window(window_id: int) -> np.ndarray | None:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    r = subprocess.run(
        ["screencapture", "-x", "-o", "-l", str(window_id), path], capture_output=True
    )
    img = cv2.imread(path) if r.returncode == 0 else None
    Path(path).unlink(missing_ok=True)
    return trim_top_blank(img) if img is not None else None


def trim_top_blank(img: np.ndarray, level: int = 245) -> np.ndarray:
    """Drop the all-white band Chrome leaves above the page in full screen."""
    rows = np.where(img.min(axis=(1, 2)) < level)[0]
    return img[rows[0] :] if len(rows) and rows[0] < img.shape[0] // 4 else img


def side_by_side(
    dash: np.ndarray | None, phone: np.ndarray | None, height: int = 1400
) -> np.ndarray | None:
    parts = []
    for img in (dash, phone):
        if img is not None:
            s = height / img.shape[0]
            parts.append(
                cv2.resize(
                    img, (round(img.shape[1] * s), height), interpolation=cv2.INTER_AREA
                )
            )
    if not parts:
        return None
    gap = np.full((height, 24, 3), 18, np.uint8)
    out = parts[0]
    for p in parts[1:]:
        out = np.hstack([out, gap, p])
    return out


def tap_start(serial: str | None) -> None:
    """Press the phone's ▶ เริ่ม (bottom-left pill of the stream screen, logical coords).

    HyperOS refuses `input tap` (SecurityException INJECT_EVENTS) unless
    Developer options → "USB debugging (Security settings)" is on.
    """
    adb = ["adb"] + (["-s", serial] if serial else [])
    size = subprocess.run(
        adb + ["shell", "wm", "size"], capture_output=True, text=True
    ).stdout
    w, h = map(int, size.strip().split()[-1].split("x"))
    subprocess.run(
        adb + ["shell", "input", "tap", str(round(w * 0.34)), str(round(h * 0.851))],
        check=True,
        capture_output=True,
    )


class HeadlessDashboard:
    """A headless Chrome (Playwright, system Chrome) session on the dashboard.

    It is a second Streamlit session on the SAME engine: `get_engine` is cached
    on (kind, runs dir), not the widget config, so ▶ Start here attaches to the
    already-loaded engine and calls `begin_routine()` — no rebuild. Never clicks
    ■ Stop. Needs `uv run --with playwright` (no browser download: channel=chrome).
    Works whatever Space the visible dashboard is on.
    """

    def __init__(self, url: str, width: int, height: int, scale: float, source: str):
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(channel="chrome", headless=True)
        self.page = self._browser.new_page(
            viewport={"width": width, "height": height}, device_scale_factor=scale
        )
        self.page.goto(url)
        self.page.get_by_text("Routine timeline").wait_for(timeout=60_000)
        if source:  # cosmetic: show the real source in this session's control bar
            box = self.page.get_by_role("combobox").first
            if source not in (box.input_value() or ""):
                box.click()
                self.page.get_by_role("option", name=source, exact=True).click()
        self.page.wait_for_timeout(1500)

    def start_routine(self) -> None:
        self.page.get_by_role("button", name="▶ Start").click()

    def status(self) -> str:
        try:
            return self.page.get_by_text("Status", exact=False).first.inner_text(
                timeout=2000
            )
        except Exception:
            return ""

    def grab(self) -> np.ndarray:
        png = self.page.screenshot(type="png")
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    def close(self) -> None:
        self._browser.close()
        self._pw.stop()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--interval", type=float, default=3.0, help="seconds between shots (default 3)"
    )
    ap.add_argument(
        "--duration",
        type=float,
        default=0,
        help="stop after N seconds (0 = until Ctrl-C)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output dir (default fig/screenshot/demo_<ts>)",
    )
    ap.add_argument(
        "--dashboard",
        choices=["window", "headless", "none"],
        default="window",
        help="window = the visible Chrome window (must be on screen); headless = own"
        " headless Chrome session on the same engine (any Space; needs"
        " `uv run --with playwright`); none = phone only",
    )
    ap.add_argument(
        "--title",
        default="KlaiSen",
        help="window mode: window title to match (default KlaiSen)",
    )
    ap.add_argument(
        "--url", default="http://localhost:8501/", help="headless mode: dashboard URL"
    )
    ap.add_argument(
        "--size",
        default="2056x1290",
        help="headless mode: viewport in CSS px (default 2056x1290)",
    )
    ap.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="headless mode: device scale (default 2)",
    )
    ap.add_argument(
        "--source",
        default="phone",
        help="headless mode: Camera shown in its control bar (default phone)",
    )
    ap.add_argument(
        "--start",
        action="store_true",
        help="headless mode: press the dashboard's ▶ Start (begins the routine) after the first shot",
    )
    ap.add_argument(
        "--until-finished",
        type=int,
        default=None,
        metavar="N",
        help="headless mode: stop N shots after the status reads Finished",
    )
    ap.add_argument(
        "--serial", default=None, help="adb device serial (default: the only device)"
    )
    ap.add_argument("--no-phone", action="store_true")
    ap.add_argument(
        "--no-pair", action="store_true", help="skip the side-by-side images"
    )
    ap.add_argument(
        "--png",
        action="store_true",
        help="save phone shots as PNG (~3.5 MB each) instead of JPG",
    )
    ap.add_argument(
        "--tap-start",
        type=float,
        default=None,
        metavar="S",
        help="press ▶ on the phone S seconds in",
    )
    args = ap.parse_args()

    out = (
        args.out or ROOT / "fig" / "screenshot" / f"demo_{datetime.now():%Y%m%d_%H%M%S}"
    )
    for sub in ("phone", "dashboard", "pair"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    window_id = None
    headless: HeadlessDashboard | None = None
    if args.dashboard == "window":
        window_id = find_window(args.title)
        if window_id is None:
            print(
                f"! no window titled '*{args.title}*' — open the dashboard in Chrome",
                file=sys.stderr,
            )
            return 2
        print(f"dashboard window id {window_id}")
    elif args.dashboard == "headless":
        w, h = map(int, args.size.lower().split("x"))
        headless = HeadlessDashboard(args.url, w, h, args.scale, args.source)
        print(
            f"headless dashboard session open ({w}x{h} @{args.scale:g}x) — {headless.status()!r}"
        )
    if not args.no_phone:
        grab_phone(args.serial)  # fail fast if adb isn't authorised
        print("phone ok (adb)")

    print(f"capturing every {args.interval:g}s -> {out}  (Ctrl-C to stop)", flush=True)
    rows: list[list] = []
    t0 = time.monotonic()
    tapped = args.tap_start is None
    started = not args.start
    finished_left: int | None = None
    k = 0
    try:
        while True:
            elapsed = time.monotonic() - t0
            if args.duration and elapsed > args.duration:
                break
            if finished_left is not None and finished_left <= 0:
                break
            if not tapped and elapsed >= args.tap_start:
                tapped = True
                try:
                    tap_start(args.serial)
                    print(f"[{elapsed:6.1f}s] pressed ▶ on the phone", flush=True)
                except subprocess.CalledProcessError:
                    print(
                        f"[{elapsed:6.1f}s] ! could not press ▶ (enable 'USB debugging"
                        " (Security settings)') — press it yourself",
                        flush=True,
                    )
            stamp = datetime.now().strftime("%H%M%S")
            name = f"{k:03d}_{stamp}"
            shots: dict[str, np.ndarray | None] = {"phone": None, "dash": None}
            errs: dict[str, str] = {}

            def run(key, fn, *a):
                try:
                    shots[key] = fn(*a)
                except Exception as e:  # keep going; a missed frame is not fatal
                    errs[key] = str(e)

            threads = []
            if not args.no_phone:
                threads.append(
                    threading.Thread(
                        target=run, args=("phone", grab_phone, args.serial)
                    )
                )
            if window_id is not None:
                threads.append(
                    threading.Thread(target=run, args=("dash", grab_window, window_id))
                )
            for t in threads:
                t.start()
            if headless is not None:  # Playwright's sync API stays on this thread
                run("dash", headless.grab)
            for t in threads:
                t.join()

            status = ""
            if headless is not None:
                status = headless.status().replace("\n", " ")
                if args.until_finished is not None:
                    if finished_left is None and "Finished" in status:
                        finished_left = args.until_finished
                        print(f"[{elapsed:6.1f}s] routine finished", flush=True)
                    elif finished_left is not None:
                        finished_left -= 1

            if shots["phone"] is not None:
                ext = "png" if args.png else "jpg"
                cv2.imwrite(
                    str(out / "phone" / f"{name}.{ext}"),
                    shots["phone"],
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
            if shots["dash"] is not None:
                cv2.imwrite(
                    str(out / "dashboard" / f"{name}.jpg"),
                    shots["dash"],
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
            if not args.no_pair:
                pair = side_by_side(shots["dash"], shots["phone"])
                if pair is not None:
                    cv2.imwrite(
                        str(out / "pair" / f"{name}.jpg"),
                        pair,
                        [cv2.IMWRITE_JPEG_QUALITY, 88],
                    )
            took = time.monotonic() - t0 - elapsed
            ok = (
                f"phone={'ok' if shots['phone'] is not None else 'MISS'}"
                f" dash={'ok' if shots['dash'] is not None else 'MISS'}"
            )
            print(
                f"[{elapsed:6.1f}s] {name} {ok} ({took:.2f}s)"
                f"{' | ' + status if status else ''}{' ' + str(errs) if errs else ''}",
                flush=True,
            )
            rows.append(
                [
                    k,
                    datetime.now().isoformat(timespec="seconds"),
                    f"{elapsed:.1f}",
                    shots["phone"] is not None,
                    shots["dash"] is not None,
                    f"{took:.2f}",
                    status,
                ]
            )
            if not started and headless is not None:
                started = True
                headless.start_routine()
                print(
                    f"[{elapsed:6.1f}s] pressed ▶ Start on the dashboard (routine begins)",
                    flush=True,
                )
            k += 1
            time.sleep(max(0.0, t0 + k * args.interval - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        write_index(out, rows)
        if headless is not None:
            headless.close()
    print(f"done: {k} ticks -> {out}")
    return 0


def write_index(out: Path, rows: list[list]) -> None:
    with open(out / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                ["n", "time", "elapsed_s", "phone", "dashboard", "capture_s", "status"],
                *rows,
            ]
        )


if __name__ == "__main__":
    raise SystemExit(main())
