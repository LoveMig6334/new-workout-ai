import numpy as np

import camera
import camera.ip_webcam as ip_webcam
from camera.frames import letterbox, rotate_frame


def test_ip_webcam_uses_the_shared_frame_ops():
    # one implementation, re-exported: the IP-webcam and phone sources can never
    # drift apart on rotation/letterbox geometry.
    assert ip_webcam._letterbox is letterbox
    assert ip_webcam.rotate_frame is rotate_frame
    assert camera.letterbox is letterbox and camera.rotate_frame is rotate_frame


def test_rotate_then_letterbox_portrait_phone_frame():
    # a phone in portrait sends its landscape sensor frame + rotation=90;
    # upright it is portrait, then pillarboxed into the 1280x720 pipeline frame
    sensor = np.full((540, 960, 3), 255, np.uint8)
    upright = rotate_frame(sensor, 90)
    assert upright.shape == (960, 540, 3)
    out = letterbox(upright, 1280, 720)
    assert out.shape == (720, 1280, 3)
    assert out[360, 0].tolist() == [0, 0, 0]  # left pillar
    assert out[360, 640].tolist() == [255, 255, 255]  # content
