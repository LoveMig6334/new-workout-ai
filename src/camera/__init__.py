"""Frame capture sources for the pose pipeline.

`IPWebcamCapture` pulls an MJPEG stream from an Android IP Webcam app over the
LAN; `mobile.capture.StreamCapture` (built for source "phone") receives JPEGs
pushed by the KlaiSen Android thin client. Both mirror the interface of
`capture.WebcamCapture`, so they are drop-in replacements (see CLAUDE.md
"streaming server for mobile client"). Shared frame geometry lives in
`camera.frames`.
"""

from camera.frames import letterbox, rotate_frame
from camera.ip_webcam import IPWebcamCapture, iter_jpeg_frames
from camera.select import build_capture

__all__ = [
    "IPWebcamCapture",
    "iter_jpeg_frames",
    "letterbox",
    "rotate_frame",
    "build_capture",
]
