"""`StreamCapture` — the engine-facing capture source for the Android thin client.

Drop-in for `capture.WebcamCapture` / `camera.IPWebcamCapture`: same
`start()` / `read_latest(timeout)` / `read_latest_with_ts(timeout)` / `stop()`
contract, and the timestamp advances only when a *new* frame is decoded, so the
engine's duplicate-frame gate keeps working.

Differences that matter to the engine (phase 2 builds on them):
* `start()` returns immediately — the phone may connect later. Waiting is the
  engine's job (`wait_for_client`), so the load step can show the pairing QR.
* A frame older than `stale_after_s`, or no frame because the phone dropped,
  reads as **None** after `timeout` (an IP-webcam stream would keep returning its
  last frame forever). `reconnectable = True` tells the engine such a gap is
  survivable.
* Decoding is lazy: only frames the engine actually reads are decoded, then
  turned upright from the header's rotation and letterboxed to (width, height).
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import cv2
import numpy as np

from camera.frames import letterbox, rotate_frame
from mobile.gateway import MobileGateway, UplinkFrame, get_gateway
from mobile.pairing import DEFAULT_PORT

log = logging.getLogger(__name__)


class StreamCapture:
    reconnectable = True

    def __init__(
        self,
        gateway: Optional[MobileGateway] = None,
        *,
        port: int = DEFAULT_PORT,
        width: Optional[int] = None,
        height: Optional[int] = None,
        stale_after_s: float = 2.0,
    ):
        self._gw = gateway
        self._port = port
        self._width = width
        self._height = height
        self._stale_after_s = stale_after_s
        self._cached_seq = -1
        self._cached_img: Optional[np.ndarray] = None
        self._cached_ts = 0.0
        self._departures_seen = 0
        self.decode_failures = 0

    # ── capture contract ───────────────────────────────────────────────────

    def start(self) -> None:
        """Make sure the gateway is listening. Does not wait for a phone."""
        if self._gw is None:
            self._gw = get_gateway(self._port)
        else:
            self._gw.start()
        self._departures_seen = self._gw.departures

    def stop(self) -> None:
        """Release this capture. The gateway is deliberately left running: it is
        shared and outlives engine rebuilds (the phone stays connected)."""
        self._cached_img = None
        self._cached_seq = -1

    def read_latest(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        result = self.read_latest_with_ts(timeout)
        return None if result is None else result[0]

    def read_latest_with_ts(
        self, timeout: float = 1.0
    ) -> Optional[tuple[np.ndarray, float]]:
        """(frame_copy, recv_ts) for the newest fresh frame, or None if no fresh
        frame arrives within `timeout`. `recv_ts` is this machine's monotonic
        clock at receipt; it changes only when a new frame is decoded. Returns
        early (None) when the phone leaves on purpose — see `take_departure`."""
        gw = self._require_gateway()
        deadline = time.monotonic() + timeout
        frame = gw.latest()
        while True:
            if frame is None or time.monotonic() - frame.recv_ts > self._stale_after_s:
                after = frame.recv_seq if frame is not None else 0
                frame = gw.wait_frame(
                    after, deadline - time.monotonic(), self._departures_seen
                )
                if frame is None:
                    return None
            img = self._decode(frame)
            if img is not None:
                gw.note_delivered(frame)
                return img.copy(), self._cached_ts
            # Corrupt JPEG: skip it and wait for the next one within the budget.
            frame = gw.wait_frame(
                frame.recv_seq, deadline - time.monotonic(), self._departures_seen
            )
            if frame is None:
                return None

    # ── phone-specific surface (used by the engine in phase 2) ─────────────

    @property
    def connected(self) -> bool:
        return self._gw is not None and self._gw.connected

    def wait_for_client(
        self, timeout: float, abort: Optional[Callable[[], bool]] = None
    ) -> bool:
        return self._require_gateway().wait_for_client(timeout, abort)

    def take_departure(self) -> bool:
        """True once after the user tapped Disconnect on the phone (even if a
        phone has connected again since). A lost connection does not count."""
        count = self._require_gateway().departures
        left, self._departures_seen = count != self._departures_seen, count
        return left

    def status(self) -> dict:
        """Link + pairing info for `CameraStage` and the dashboard."""
        gw = self._require_gateway()
        client = gw.client
        info = dict(gw.stats())
        info.update(
            pair_url=gw.pair_url,
            usb_pair_url=gw.usb_pair_url,
            port=gw.port,
            app=client.app if client else None,
            camera=dict(client.camera) if client else None,
            decode_failures=self.decode_failures,
        )
        return info

    # ── internals ──────────────────────────────────────────────────────────

    def _require_gateway(self) -> MobileGateway:
        if self._gw is None:
            raise RuntimeError("StreamCapture.start() has not been called")
        return self._gw

    def _decode(self, frame: UplinkFrame) -> Optional[np.ndarray]:
        if frame.recv_seq == self._cached_seq and self._cached_img is not None:
            return self._cached_img
        img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.decode_failures += 1
            log.debug("undecodable JPEG from phone (seq %s)", frame.header.seq)
            return None
        if frame.header.rotation:
            img = rotate_frame(img, frame.header.rotation)
        if self._width and self._height:
            img = letterbox(img, self._width, self._height)
        self._cached_seq = frame.recv_seq
        self._cached_img = img
        self._cached_ts = frame.recv_ts
        return img
