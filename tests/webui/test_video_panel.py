import base64

from engine.state import CameraStage, PoseStage
from webui.components.video import camera_caption, pose_caption


def test_camera_caption_reports_source_resolution_and_fps():
    cap = camera_caption(
        CameraStage(
            source="webcam", connected=True, frame_w=1280, frame_h=720, fps=28.6
        )
    )
    assert "webcam" in cap
    assert "1280×720" in cap
    assert "29 fps" in cap or "28 fps" in cap


def test_camera_caption_shows_the_ip_host_when_streaming():
    cap = camera_caption(
        CameraStage(source="ip", url="http://192.168.1.42:8080/video", connected=True)
    )
    assert "192.168.1.42" in cap


def test_camera_caption_flags_a_disconnected_source():
    assert "disconnected" in camera_caption(CameraStage(connected=False)).lower()


def test_pose_caption_reports_confidence_view_and_latency():
    cap = pose_caption(
        PoseStage(ok=True, mean_score=0.81, view="front", view_ok=True, infer_ms=18.4)
    )
    assert "0.81" in cap
    assert "front" in cap
    assert "18.4 ms" in cap


def test_pose_caption_warns_on_invalid_framing():
    assert "⚠" in pose_caption(PoseStage(view="side", view_ok=False))


def test_frames_are_inlined_as_data_urls_so_no_media_file_can_404_mid_fetch():
    """Raw bytes to `st.image` go through the MediaFileManager, which deletes
    the previous frame at the end of every 30 Hz fragment run — the browser's
    still-in-flight fetch 404s and the panel blinks. A `data:` URL bypasses it."""
    from webui.components.video import jpeg_data_url

    jpeg = b"\xff\xd8\xff\xe0fake-jpeg-bytes\xff\xd9"
    url = jpeg_data_url(jpeg)
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == jpeg


# ── source="phone" (Android thin client) ───────────────────────────────────────

_PAIR = "ws://192.168.0.10:8765/v1/stream?token=" + "f" * 32


def test_phone_caption_while_waiting_lost_and_streaming():
    waiting = CameraStage(source="phone", connected=False, pair_url=_PAIR)
    assert "scan the QR" in camera_caption(waiting)

    lost = CameraStage(source="phone", connected=False, client="Pixel 8", frame_seq=40)
    assert "lost" in camera_caption(lost) and "paused" in camera_caption(lost)

    live = CameraStage(
        source="phone",
        connected=True,
        client="Pixel 8",
        frame_w=1280,
        frame_h=720,
        fps=29.7,
        link={"kbps": 2600.0, "rtt_ms": 12.4, "overwritten": 3},
    )
    cap = camera_caption(live)
    assert "Pixel 8" in cap and "1280×720" in cap and "30 fps" in cap
    assert "2.6 Mbit/s" in cap and "rtt 12 ms" in cap and "3 dropped" in cap


def test_the_qr_replaces_the_video_whenever_no_phone_is_on_the_line():
    from webui.components.video import needs_pairing

    cam = CameraStage(source="phone", connected=False, pair_url=_PAIR)
    assert needs_pairing(cam)  # never paired, or disconnected
    dropped = CameraStage(source="phone", connected=False, frame_seq=40, jpeg=b"x")
    assert needs_pairing(dropped)
    frozen = CameraStage(source="phone", client="Pixel 8", frame_seq=40, jpeg=b"x")
    assert not needs_pairing(frozen)  # still on the line, just no frames
    live = CameraStage(source="phone", connected=True, client="Pixel 8", frame_seq=1)
    assert not needs_pairing(live)
    assert not needs_pairing(CameraStage(source="webcam", connected=False))


def test_link_summary_omits_missing_fields():
    from webui.components.video import link_summary

    assert link_summary({}) == ""
    assert (
        link_summary({"kbps": 1000.0, "rtt_ms": None, "overwritten": 0}) == "1.0 Mbit/s"
    )


def test_qr_data_url_encodes_the_pair_url():
    import cv2
    import numpy as np

    from webui.components.video import qr_data_url

    url = qr_data_url(_PAIR)
    assert url.startswith("data:image/png;base64,")
    png = base64.b64decode(url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert cv2.QRCodeDetector().detectAndDecode(img)[0] == _PAIR
    assert qr_data_url(_PAIR) is url  # cached across 30 Hz reruns
