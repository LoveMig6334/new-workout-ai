import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from exercises.neck_flexion_stretch import NeckFlexionStretch


def _frame(ear, shoulder, side="left"):
    kps = np.zeros((17, 2), dtype=np.float32)
    if side == "left":
        kps[3], kps[5] = ear, shoulder  # L_ear, L_shoulder
    else:
        kps[4], kps[6] = ear, shoulder  # R_ear, R_shoulder
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0,
        keypoints_2d=kps,
        scores=scores,
        frame_shape=(720, 1280),
        keypoints_3d=None,
    )


def test_metadata():
    ex = NeckFlexionStretch()
    assert ex.name == "neck_flexion_stretch"
    assert ex.target.side is None
    assert [j.name for j in ex.target.joints] == ["neck_flexion"]
    assert CameraView.SIDE in ex.target.valid_views
    assert CameraView.FRONT not in ex.target.valid_views


def test_in_target_when_head_flexed_forward():
    # ear well forward of and above the shoulder -> ~35 deg forward flexion.
    # neck_flexion_2d = atan2(dx, up_y); dx = ear_x - sh_x = 70, up_y = 100.
    f = _frame(ear=(170.0, 100.0), shoulder=(100.0, 200.0))
    ex = NeckFlexionStretch()
    in_target, _ = score_frame(ex.target, ex.measure(f))
    assert in_target is True


def test_out_of_target_when_head_upright():
    # ear directly above shoulder -> ~0 deg flexion, below the 20 deg floor
    f = _frame(ear=(100.0, 100.0), shoulder=(100.0, 200.0))
    ex = NeckFlexionStretch()
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert violations[0].name == "neck_flexion"
