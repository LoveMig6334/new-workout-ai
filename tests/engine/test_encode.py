import cv2
import numpy as np

from engine.encode import mirror, to_jpeg


def test_to_jpeg_returns_decodable_bytes():
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    data = to_jpeg(frame)
    assert data[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None


def test_to_jpeg_downscales_wide_frames():
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    decoded = cv2.imdecode(
        np.frombuffer(to_jpeg(frame, max_width=640), np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded.shape[1] == 640
    assert decoded.shape[0] == 360


def test_to_jpeg_leaves_small_frames_alone():
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    decoded = cv2.imdecode(
        np.frombuffer(to_jpeg(frame, max_width=640), np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded.shape[:2] == (120, 160)


def test_lower_quality_produces_smaller_payloads():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    assert len(to_jpeg(frame, quality=30)) < len(to_jpeg(frame, quality=95))


def test_mirror_flips_horizontally_without_mutating():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[0, 0] = 255
    out = mirror(frame)
    assert out[0, 3, 0] == 255
    assert frame[0, 3, 0] == 0
