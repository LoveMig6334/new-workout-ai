"""Phone simulator -> gateway -> StreamCapture, end to end over a real socket.
This is the phase-1 integration test: the same path the Android app will use."""

import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from engine.state import EngineSnapshot
from mobile.capture import StreamCapture
from mobile.gateway import MobileGateway
from mobile.sim import PhoneSimulator, pattern_frame, sensor_view, upright_size
from scripts.phone_sim import parse_args

TOKEN = "c" * 32


@pytest.fixture
def gw():
    g = MobileGateway(0, host="127.0.0.1", token=TOKEN, downlink_hz=50.0).start()
    yield g
    g.close()


def _url(gw):
    return f"ws://127.0.0.1:{gw.port}/v1/stream?token={TOKEN}"


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_sensor_view_is_undone_by_the_header_rotation(rotation):
    from camera.frames import rotate_frame

    upright = pattern_frame(0, *upright_size((96, 54), rotation))
    sensor = sensor_view(upright, rotation)
    assert sensor.shape[:2] == (54, 96)  # sensor frame is always landscape
    assert np.array_equal(rotate_frame(sensor, rotation), upright)


@pytest.mark.parametrize("rotation", [0, 90, 270])
def test_upright_frames_arrive_upright(gw, rotation):
    sim = PhoneSimulator(_url(gw), rotation=rotation, size=(320, 180), fps=60)
    stats = sim.run(max_frames=10)
    assert stats.sent == 10 and stats.acked == 10 and stats.close_code in (1000, None)

    cap = StreamCapture(gw)
    cap.start()
    t = threading.Thread(
        target=lambda: PhoneSimulator(
            _url(gw), rotation=rotation, size=(320, 180), fps=60
        ).run(max_frames=5)
    )
    t.start()
    img = cap.read_latest(timeout=3.0)
    t.join(timeout=5)
    assert img is not None
    up_w, up_h = upright_size((320, 180), rotation)
    assert img.shape == (up_h, up_w, 3)
    top, bottom = img[: up_h // 20].mean(), img[-up_h // 20 :].mean()
    assert top > 200 > bottom  # the white 'UP' bar is at the top


def test_simulator_reaches_30_fps_with_acks(gw):
    sim = PhoneSimulator(_url(gw), fps=30, size=(960, 540))
    stats = sim.run(duration_s=1.0)
    assert stats.fps >= 25
    assert stats.acked == stats.sent and stats.skipped == 0
    assert stats.rtt_p50_ms is not None and stats.rtt_p50_ms < 50


def test_drop_stale_gate_skips_instead_of_queueing(gw):
    sim = PhoneSimulator(_url(gw), fps=200, max_in_flight=0, size=(64, 36))
    stats = sim.run(duration_s=0.2)
    assert stats.sent == 0 and stats.skipped > 0  # link "busy": nothing queued


def test_controls_and_state_round_trip(gw):
    class Controls:
        calls = []

        def begin_routine(self):
            self.calls.append("start")
            box["snap"] = replace(box["snap"], seq=2, status="running")

    box = {"snap": replace(EngineSnapshot.empty(), seq=1, status="ready")}
    controls = Controls()
    gw.attach(lambda: box["snap"], controls=controls)
    sim = PhoneSimulator(_url(gw), size=(64, 36), fps=30)
    sim.run(duration_s=0.6, on_connected=lambda s: s.send_control("start"))
    assert controls.calls == ["start"]
    assert sim.last_state is not None and sim.last_state["status"] == "running"


def test_bad_token_fails_to_connect(gw):
    from websockets.exceptions import InvalidStatus

    with pytest.raises(InvalidStatus):
        PhoneSimulator(_url(gw).replace(TOKEN, "nope")).run(max_frames=1)


def test_cli_args():
    args = parse_args(
        ["ws://x/v1/stream?token=t", "--rotate", "90", "--size", "640x360"]
    )
    assert args.rotate == 90 and args.size == (640, 360) and args.source == "synthetic"
    with pytest.raises(SystemExit):
        parse_args(["ws://x", "--source", "video"])  # needs --video
    with pytest.raises(SystemExit):
        parse_args(["ws://x", "--size", "big"])


def test_capture_waits_then_reads_when_phone_connects_late(gw):
    cap = StreamCapture(gw)
    cap.start()
    assert cap.wait_for_client(0.1) is False
    t = threading.Thread(
        target=lambda: (
            time.sleep(0.2),
            PhoneSimulator(_url(gw), size=(64, 36)).run(duration_s=0.5),
        )
    )
    t.start()
    assert cap.wait_for_client(2.0) is True
    assert cap.read_latest(timeout=2.0) is not None
    t.join(timeout=3)


# ── `python -m mobile` (headless) ──────────────────────────────────────────────


def test_preview_parse_args():
    from mobile.__main__ import _parse_args

    args = _parse_args(["--port", "9000", "--token", "t", "--no-window"])
    assert args.port == 9000 and args.token == "t" and args.no_window
    with pytest.raises(SystemExit):
        _parse_args(["--width", "640"])  # needs --height too


def test_preview_headless_saves_an_upright_snapshot(tmp_path, capsys):
    import socket

    import cv2

    from mobile.__main__ import main

    with socket.socket() as s:  # find a free port for the preview's own gateway
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"ws://127.0.0.1:{port}/v1/stream?token=demo"
    shot = tmp_path / "first.jpg"

    def phone():
        time.sleep(0.5)
        PhoneSimulator(url, rotation=90, size=(320, 180)).run(duration_s=1.5)

    t = threading.Thread(target=phone)
    t.start()
    code = main(
        [
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--token",
            "demo",
            "--no-window",
            "--no-qr",
            "--duration",
            "2.5",
            "--snapshot",
            str(shot),
        ]
    )
    t.join(timeout=5)
    assert code == 0
    img = cv2.imread(str(shot))
    assert img.shape == (320, 180, 3)  # portrait, upright
    assert img[:10].mean() > 200 > img[-10:].mean()
    out = capsys.readouterr().out
    assert "adb reverse tcp:%d tcp:%d" % (port, port) in out
    assert "uplink" in out


def test_simulator_goodbye_reads_as_a_disconnect_and_a_plain_stop_does_not(gw):
    for goodbye, expected in ((False, 0), (True, 1)):
        PhoneSimulator(_url(gw), size=(64, 36), fps=60).run(
            max_frames=2, goodbye=goodbye
        )
        deadline = time.monotonic() + 2
        while gw.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert gw.departures == expected
