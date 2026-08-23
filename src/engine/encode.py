"""Frame -> JPEG bytes. The only place the engine turns pixels into something
the UI can consume; the UI never receives an ndarray frame."""

from __future__ import annotations

import cv2
import numpy as np


def mirror(frame_bgr: np.ndarray) -> np.ndarray:
    """Selfie-view horizontal flip (copy, not a view)."""
    return np.ascontiguousarray(frame_bgr[:, ::-1])


def to_jpeg(frame_bgr: np.ndarray, max_width: int = 960, quality: int = 72) -> bytes:
    """Downscale to at most `max_width` and JPEG-encode.

    Runs on the engine thread so the UI thread's only cost is shipping bytes over
    the websocket. 960 px @ q72 is ~50 KB for a webcam frame — comfortable at the
    UI's ~8 Hz video refresh on localhost.
    """
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
