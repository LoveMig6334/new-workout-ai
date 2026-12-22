"""A Python stand-in for the Android thin client, speaking protocol v1.

Used by `scripts/phone_sim.py`, by the tests, and by benchmarks, so the server
side can be developed and measured with no phone. It behaves like the planned
app: sends `hello`, streams JPEGs with a per-frame rotation, gates sending on
unacknowledged frames (drop-stale: skip, never queue), and collects the
downlink (`ack`, `state`, `event`, `error`).

A real phone delivers its *sensor* frame (landscape) plus the rotation that
makes it upright; `sensor_view` simulates that from an upright image, so the
server's rotation must restore the original orientation.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from camera.frames import rotate_frame
from mobile.protocol import (
    GOODBYE,
    FLAG_FRONT_CAMERA,
    FrameHeader,
    control_message,
    encode_frame,
    hello_message,
)


def sensor_view(upright: np.ndarray, rotation: int) -> np.ndarray:
    """What the camera sensor would deliver for an `upright` scene when the
    phone reports `rotation` (clockwise degrees to make it upright): the
    inverse rotation."""
    return rotate_frame(upright, (360 - rotation) % 360)


def pattern_frame(index: int, width: int, height: int) -> np.ndarray:
    """Upright synthetic frame: a bright 'UP' bar along the top edge (so the
    orientation is checkable after the round trip), a sweeping bar for motion,
    and the frame counter."""
    img = np.full((height, width, 3), 40, np.uint8)
    img[: max(4, height // 10), :] = (255, 255, 255)  # top marker
    x = (index * 8) % max(1, width)
    img[height // 3 : 2 * height // 3, x : x + max(4, width // 40)] = (0, 200, 255)
    cv2.putText(
        img,
        f"UP  #{index}",
        (10, max(30, height // 10 + 40)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.6, width / 900),
        (255, 255, 255),
        2,
    )
    return img


def upright_size(size: tuple[int, int], rotation: int) -> tuple[int, int]:
    """(w, h) of the upright scene for a landscape sensor `size` (w, h)."""
    w, h = size
    return (h, w) if rotation in (90, 270) else (w, h)


@dataclass
class SimStats:
    sent: int = 0
    acked: int = 0
    skipped: int = 0  # frames not sent because the link was still busy
    bytes: int = 0
    elapsed_s: float = 0.0
    rtt_ms: list = field(default_factory=list)
    close_code: Optional[int] = None
    close_reason: str = ""

    @property
    def fps(self) -> float:
        return self.sent / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def rtt_p50_ms(self) -> Optional[float]:
        return statistics.median(self.rtt_ms) if self.rtt_ms else None


class PhoneSimulator:
    def __init__(
        self,
        url: str,
        source: Optional[Callable[[int], Optional[np.ndarray]]] = None,
        *,
        device: str = "phone-sim",
        rotation: int = 0,
        fps: float = 30.0,
        quality: int = 70,
        size: tuple[int, int] = (960, 540),
        front_camera: bool = False,
        max_in_flight: int = 2,
        on_message: Optional[Callable[[dict], None]] = None,
    ):
        """`source(i)` returns the i-th UPRIGHT frame (any size; it is resized
        to the upright target) or None to end the stream. Default: pattern_frame."""
        self.url = url
        self.rotation = rotation
        self.fps = fps
        self.quality = quality
        self.size = size
        self.flags = FLAG_FRONT_CAMERA if front_camera else 0
        self.max_in_flight = max_in_flight
        self.device = device
        self.on_message = on_message
        up_w, up_h = upright_size(size, rotation)
        self._source = source or (lambda i: pattern_frame(i, up_w, up_h))
        self._up_size = (up_w, up_h)

        self.stats = SimStats()
        self.last_state: Optional[dict] = None
        self.messages: list[dict] = []
        self._lock = threading.Lock()
        self._in_flight: dict[int, float] = {}
        self._ws = None
        self.welcome = threading.Event()

    # ── encoding ───────────────────────────────────────────────────────────

    def encode(self, upright: np.ndarray, seq: int) -> bytes:
        if (upright.shape[1], upright.shape[0]) != self._up_size:
            upright = cv2.resize(upright, self._up_size, interpolation=cv2.INTER_AREA)
        sensor = sensor_view(upright, self.rotation)
        ok, buf = cv2.imencode(".jpg", sensor, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        h, w = sensor.shape[:2]
        header = FrameHeader(
            seq=seq,
            capture_ts_us=time.monotonic_ns() // 1000,
            width=w,
            height=h,
            rotation=self.rotation,
            flags=self.flags,
        )
        return encode_frame(header, buf.tobytes())

    # ── session ────────────────────────────────────────────────────────────

    def send_control(self, action: str, language: str | None = None) -> None:
        if self._ws is None:
            raise RuntimeError("not connected")
        self._ws.send(json.dumps(control_message(action, language)))

    def run(
        self,
        *,
        duration_s: Optional[float] = None,
        max_frames: Optional[int] = None,
        stop: Optional[threading.Event] = None,
        on_connected: Optional[Callable[["PhoneSimulator"], None]] = None,
        goodbye: bool = False,
    ) -> SimStats:
        """Connect, stream until a limit / `stop` / the source ends / the server
        closes, then return the stats. `goodbye` ends it like the app's
        Disconnect button; without it the server sees a lost connection."""
        stop = stop or threading.Event()
        with connect(self.url, proxy=None, compression=None, open_timeout=5) as ws:
            self._ws = ws
            ws.send(
                json.dumps(
                    hello_message(
                        self.device,
                        app="phone-sim",
                        camera={
                            "facing": "front" if self.flags else "back",
                            "w": self.size[0],
                            "h": self.size[1],
                            "fps": self.fps,
                        },
                    )
                )
            )
            reader = threading.Thread(
                target=self._read_loop, args=(ws, stop), daemon=True
            )
            reader.start()
            if not self.welcome.wait(timeout=5.0):
                stop.set()
            elif on_connected is not None:
                on_connected(self)
            t0 = time.monotonic()
            period = 1.0 / self.fps if self.fps > 0 else 0.0
            next_t = t0
            i = 0
            try:
                while not stop.is_set():
                    if duration_s is not None and time.monotonic() - t0 >= duration_s:
                        break
                    if max_frames is not None and self.stats.sent >= max_frames:
                        break
                    frame = self._source(i)
                    if frame is None:
                        break
                    i += 1
                    with self._lock:
                        busy = len(self._in_flight) >= self.max_in_flight
                    if busy:
                        self.stats.skipped += 1  # drop-stale, exactly like the app
                    else:
                        seq = self.stats.sent + 1
                        msg = self.encode(frame, seq)
                        with self._lock:
                            self._in_flight[seq] = time.monotonic()
                        ws.send(msg)
                        self.stats.sent += 1
                        self.stats.bytes += len(msg)
                    next_t += period
                    delay = next_t - time.monotonic()
                    if delay > 0:
                        stop.wait(delay)
                    else:
                        next_t = time.monotonic()
                # let the last acks arrive
                deadline = time.monotonic() + 1.0
                while (
                    self._in_flight
                    and time.monotonic() < deadline
                    and reader.is_alive()
                ):
                    time.sleep(0.01)
            except ConnectionClosed:
                pass
            finally:
                self.stats.elapsed_s = time.monotonic() - t0
                stop.set()
            if goodbye:
                ws.close(*GOODBYE)
        reader.join(timeout=2.0)
        self._ws = None
        self.stats.close_code = ws.close_code
        self.stats.close_reason = ws.close_reason or ""
        return self.stats

    def _read_loop(self, ws, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                try:
                    raw = ws.recv(timeout=0.2)
                except TimeoutError:
                    continue
                msg = json.loads(raw)
                kind = msg.get("t")
                if kind == "ack":
                    with self._lock:
                        sent_at = self._in_flight.pop(msg["seq"], None)
                    if sent_at is not None:
                        self.stats.acked += 1
                        self.stats.rtt_ms.append((time.monotonic() - sent_at) * 1000.0)
                    continue
                if kind == "welcome":
                    self.welcome.set()
                elif kind == "state":
                    self.last_state = msg
                self.messages.append(msg)
                if self.on_message is not None:
                    self.on_message(msg)
        except ConnectionClosed:
            stop.set()
