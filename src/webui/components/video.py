"""Steps 1 and 2: the camera feed and the pose model's output."""

from __future__ import annotations

import base64
from urllib.parse import urlparse

import streamlit as st

from engine.state import CameraStage, PoseStage
from webui.components.stage_card import stage_card
from webui.format import fmt_ms, view_label

_PLACEHOLDER = "Waiting for the first frame…"

# The five joints the view gate + head_lateral_tilt_2d depend on.
_KEY_JOINTS = (("nose", 0), ("L-ear", 3), ("R-ear", 4), ("L-sh", 5), ("R-sh", 6))


def jpeg_data_url(jpeg: bytes) -> str:
    """Inline a JPEG as a `data:` URL for `st.image`.

    Passing raw bytes to `st.image` registers them with Streamlit's
    MediaFileManager and ships the browser a `/media/<hash>` URL to fetch over
    HTTP. The manager keys files by element position, so each new frame at the
    same position orphans the previous one, and Streamlit removes orphans at
    the end of EVERY script run — including each 30 Hz fragment rerun. Whenever
    the browser's fetch of frame N lands after fragment run N+1 has already
    deleted it, the request 404s and the `<img>` goes blank for a frame: the
    camera panel "blinks". Measured with a headless-Chrome MutationObserver on
    the fake engine (an idle machine, loopback): 6 failed loads in 890 frame
    swaps over 20 s; the real pipeline at ~140 % CPU is far worse. A data URL
    never touches the media manager or the network, so there is nothing to
    delete and nothing to 404 — the same frame bytes, inlined in the delta.
    """
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def camera_caption(cam: CameraStage) -> str:
    if not cam.connected:
        return "disconnected — check the camera or the IP Webcam URL"
    where = cam.source
    if cam.source == "ip" and cam.url:
        where = f"ip · {urlparse(cam.url).hostname}"
    return f"{where} · {cam.frame_w}×{cam.frame_h} · {cam.fps:.0f} fps"


def pose_caption(pose: PoseStage) -> str:
    return (
        f"mean confidence {pose.mean_score:.2f} · "
        f"{view_label(pose.view, pose.view_ok)} · {fmt_ms(pose.infer_ms)}"
    )


def joint_confidences(pose: PoseStage) -> str:
    """Appended to the pose caption instead of five metric tiles — keeps step 2
    the same height as step 1 so the grid stays on one screen."""
    if pose.scores is None:
        return ""
    return " · ".join(f"{name} {float(pose.scores[i]):.2f}" for name, i in _KEY_JOINTS)


def camera_panel(snapshot) -> None:
    cam = snapshot.camera
    with stage_card(
        "1 · Camera input",
        "ok" if cam.connected else "warn",
        f"{cam.fps:.0f} fps",
    ):
        if cam.jpeg:
            st.image(jpeg_data_url(cam.jpeg), width="stretch")
        else:
            st.info(_PLACEHOLDER)
        st.caption(camera_caption(cam))


def pose_panel(snapshot) -> None:
    pose = snapshot.pose
    status = "ok" if (pose.ok and pose.view_ok) else "warn"
    with stage_card("2 · Pose estimation", status, fmt_ms(pose.infer_ms)):
        if pose.overlay_jpeg:
            st.image(jpeg_data_url(pose.overlay_jpeg), width="stretch")
        else:
            st.info(_PLACEHOLDER)
        joints = joint_confidences(pose)
        st.caption(pose_caption(pose) + (f" · {joints}" if joints else ""))
