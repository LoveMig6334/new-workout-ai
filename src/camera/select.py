"""Pick a frame-capture source from CLI args. Kept separate from the entry
points so the selection logic is testable without importing the heavy pipeline
modules (Pose2D, MotionBERT, Qwen)."""

from __future__ import annotations

from camera.ip_webcam import IPWebcamCapture
from capture import WebcamCapture


def build_capture(
    source: str,
    url: str | None,
    *,
    width: int,
    height: int,
    rotate: int = 0,
    port: int = 8765,
):
    """Return a capture source. `source` is "webcam" (local device 0), "ip"
    (Android IP Webcam MJPEG stream — `url` required) or "phone" (the KlaiSen
    Android thin client pushing to the mobile gateway on `port`; `url` and
    `rotate` are ignored — the phone sends its rotation with every frame).
    `width`/`height` set the frame size every source delivers (the remote
    sources letterbox the phone's native resolution to fit), so downstream code
    sees a consistent size regardless of source. `rotate` (0/90/180/270,
    clockwise) fixes a phone held in portrait streaming its landscape sensor
    frame through IP Webcam; ignored for the local webcam. Raises ValueError if
    source=="ip" without a url."""
    if source == "phone":
        from mobile.capture import StreamCapture  # deferred: starts no server

        return StreamCapture(port=port, width=width, height=height)
    if source == "ip":
        if not url:
            raise ValueError(
                "source 'ip' requires --url (e.g. http://192.168.1.42:8080/video)"
            )
        return IPWebcamCapture(url, width=width, height=height, rotate=rotate)
    return WebcamCapture(device=0, width=width, height=height)
