"""StreamCapture: the capture-seam contract (same guarantees the engine relies on
from WebcamCapture / IPWebcamCapture) plus rotation, letterbox, staleness."""

import json
import time

import cv2
import numpy as np
import pytest
from websockets.sync.client import connect

from camera import build_capture
from mobile.capture import StreamCapture
from mobile.gateway import MobileGateway, UplinkFrame
from mobile.protocol import FrameHeader, encode_frame, hello_message

TOKEN = "b" * 32


def _jpeg(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _marked_landscape(h=40, w=80):
    """Landscape frame, white block in the TOP-LEFT corner so orientation is
    checkable after rotation."""
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 4, : w // 4] = 255
    return img


@pytest.fixture
def gw():
    g = MobileGateway(0, host="127.0.0.1", token=TOKEN, hello_timeout_s=1.0).start()
    yield g
    g.close()


@pytest.fixture
def phone(gw):
    ws = connect(f"ws://127.0.0.1:{gw.port}/v1/stream?token={TOKEN}", proxy=None)
    ws.send(json.dumps(hello_message("sim")))
    yield ws
    ws.close()


def _send(ws, img, seq, rotation=0):
    h, w = img.shape[:2]
    header = FrameHeader(
        seq=seq, capture_ts_us=seq, width=w, height=h, rotation=rotation
    )
    ws.send(encode_frame(header, _jpeg(img)))
    while json.loads(ws.recv(timeout=2))["t"] != "ack":
        pass


# ── contract ───────────────────────────────────────────────────────────────────


def test_read_before_start_raises():
    with pytest.raises(RuntimeError, match="start"):
        StreamCapture().read_latest(timeout=0.01)


def test_no_phone_reads_none_after_timeout(gw):
    cap = StreamCapture(gw)
    cap.start()
    t0 = time.monotonic()
    assert cap.read_latest(timeout=0.2) is None
    assert 0.15 < time.monotonic() - t0 < 1.0
    assert not cap.connected


def test_reads_decoded_frame_and_ts_is_stable_without_new_frames(gw, phone):
    cap = StreamCapture(gw)
    cap.start()
    _send(phone, _marked_landscape(), seq=1)
    r1 = cap.read_latest_with_ts(timeout=1.0)
    assert r1 is not None and r1[0].shape == (40, 80, 3)
    r2 = cap.read_latest_with_ts(timeout=1.0)
    assert r2[1] == r1[1]  # same frame -> same ts (engine dedup gate)
    r2[0][:] = 7  # caller owns a copy
    assert cap.read_latest(timeout=1.0).max() == 255
    _send(phone, _marked_landscape(), seq=2)
    r3 = cap.read_latest_with_ts(timeout=1.0)
    assert r3[1] > r1[1]  # new frame -> ts advances


def test_rotation_from_header_turns_frame_upright(gw, phone):
    cap = StreamCapture(gw)
    cap.start()
    _send(phone, _marked_landscape(), seq=1, rotation=90)
    img = cap.read_latest(timeout=1.0)
    assert img.shape == (80, 40, 3)  # portrait now
    # clockwise 90: the top-left block ends up top-right
    assert img[2, -2].mean() > 200 and img[2, 2].mean() < 50


def test_letterbox_to_pipeline_size(gw, phone):
    cap = StreamCapture(gw, width=320, height=180)
    cap.start()
    _send(phone, _marked_landscape(), seq=1, rotation=90)  # portrait into 16:9
    img = cap.read_latest(timeout=1.0)
    assert img.shape == (180, 320, 3)
    assert img[90, 0].tolist() == [0, 0, 0]  # pillarbox


def test_status_reports_pairing_and_link(gw, phone):
    cap = StreamCapture(gw)
    cap.start()
    _send(phone, _marked_landscape(), seq=1)
    cap.read_latest(timeout=1.0)
    s = cap.status()
    assert s["connected"] and s["device"] == "sim"
    assert TOKEN in s["pair_url"] and s["usb_pair_url"].startswith("ws://127.0.0.1:")
    assert s["port"] == gw.port and s["frames"] == 1 and s["overwritten"] == 0
    assert cap.wait_for_client(0.5) is True and cap.connected


def test_phone_disconnect_reads_none(gw, phone):
    cap = StreamCapture(gw)
    cap.start()
    _send(phone, _marked_landscape(), seq=1)
    assert cap.read_latest(timeout=1.0) is not None
    phone.close()
    deadline = time.monotonic() + 2
    while gw.connected and time.monotonic() < deadline:
        time.sleep(0.01)
    assert cap.read_latest(timeout=0.2) is None


def test_stop_leaves_the_gateway_running(gw):
    cap = StreamCapture(gw)
    cap.start()
    cap.stop()
    assert gw.running


# ── staleness + corrupt frames, against a scripted gateway ─────────────────────


class _ScriptedGateway:
    departures = 0

    def __init__(self, frames):
        self.frames = list(frames)
        self.delivered = []

    def start(self):
        return self

    def latest(self):
        return self.frames[0] if self.frames else None

    def wait_frame(self, after, timeout, departures=None):
        newer = [f for f in self.frames if f.recv_seq > after]
        if newer:
            return newer[-1]
        time.sleep(max(0.0, timeout))
        return None

    def note_delivered(self, frame):
        self.delivered.append(frame.recv_seq)


def _uplink(recv_seq, jpeg, age_s=0.0):
    h = FrameHeader(seq=recv_seq, capture_ts_us=0, width=8, height=8)
    return UplinkFrame(h, jpeg, time.monotonic() - age_s, recv_seq, client_id=1)


def test_stale_frame_reads_none():
    stale = _uplink(1, _jpeg(np.zeros((8, 8, 3), np.uint8)), age_s=5.0)
    cap = StreamCapture(_ScriptedGateway([stale]), stale_after_s=2.0)
    cap.start()
    assert cap.read_latest(timeout=0.05) is None  # frozen phone looks like a gap


def test_corrupt_jpeg_is_skipped_for_the_next_frame():
    good = _jpeg(np.full((8, 8, 3), 200, np.uint8))
    gw = _ScriptedGateway([_uplink(1, b"\xff\xd8garbage\xff\xd9"), _uplink(2, good)])
    cap = StreamCapture(gw)
    cap.start()
    img = cap.read_latest(timeout=0.5)
    assert img is not None and img.mean() > 150
    assert cap.decode_failures == 1 and gw.delivered == [2]


def test_build_capture_phone_returns_streamcapture_without_starting_a_server():
    cap = build_capture("phone", None, width=1280, height=720, port=0)
    assert isinstance(cap, StreamCapture)
    assert cap.reconnectable is True
    assert cap._gw is None  # nothing bound until start()


def test_only_the_apps_goodbye_counts_as_leaving(gw, phone):
    def wait_gone():
        deadline = time.monotonic() + 2
        while gw.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not gw.connected

    cap = StreamCapture(gw)
    cap.start()
    _send(phone, _marked_landscape(), seq=1)
    assert cap.take_departure() is False
    phone.close()  # closed, but not by the Disconnect button
    wait_gone()
    assert cap.take_departure() is False

    again = connect(f"ws://127.0.0.1:{gw.port}/v1/stream?token={TOKEN}", proxy=None)
    again.send(json.dumps(hello_message("sim")))
    _send(again, _marked_landscape(), seq=1)
    assert cap.read_latest(timeout=1.0) is not None
    again.close(1000, "bye")  # StreamClient.disconnect() in the Android app
    wait_gone()
    t0 = time.monotonic()
    assert cap.read_latest(timeout=2.0) is None
    assert time.monotonic() - t0 < 0.5  # noticed at once, not after the timeout
    assert cap.take_departure() is True
    assert cap.take_departure() is False  # reported once
