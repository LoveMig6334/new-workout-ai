"""Pure frame geometry shared by every remote capture source.

`IPWebcamCapture` (MJPEG pulled from the IP Webcam app) and
`mobile.capture.StreamCapture` (JPEGs pushed by the Android thin client) both
turn a phone frame upright and conform it to the pipeline's frame size with
these two functions, so pose geometry is identical whichever source is used.
"""

from __future__ import annotations

import cv2
import numpy as np

_ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_frame(frame: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate `frame` clockwise by 0 / 90 / 180 / 270 degrees. A phone held in
    portrait streams its landscape sensor frame unrotated, so the person arrives
    lying on their side; 90 puts them upright. Applied *before* letterboxing so
    the rotated (now portrait) frame is pillarboxed into the pipeline's size."""
    if degrees not in _ROTATIONS:
        raise ValueError(f"rotate must be one of {sorted(_ROTATIONS)}, got {degrees}")
    code = _ROTATIONS[degrees]
    return frame if code is None else cv2.rotate(frame, code)


def letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize `frame` to exactly (height, width) preserving aspect ratio, padding
    the remainder with black bars.

    Uses a single uniform scale for both axes, so pose geometry is preserved —
    `head_lateral_tilt_2d` and the other atan2/ratio measurements are unchanged
    (a direct, non-uniform resize would distort the angles). Returns the input
    untouched when it is already the target size.
    """
    h, w = frame.shape[:2]
    if (w, h) == (width, height):
        return frame
    scale = min(width / w, height / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=frame.dtype)
    x0, y0 = (width - new_w) // 2, (height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas
