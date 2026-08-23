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
