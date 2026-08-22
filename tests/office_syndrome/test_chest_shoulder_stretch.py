import math
import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from calibration import BaselinePose
from exercises.chest_shoulder_stretch import ChestShoulderStretch


def _frame(shoulder_width_px):
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[5] = (200.0 - shoulder_width_px / 2.0, 200.0)  # L_shoulder
    kps[6] = (200.0 + shoulder_width_px / 2.0, 200.0)  # R_shoulder
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0,
        keypoints_2d=kps,
        scores=scores,
        frame_shape=(720, 1280),
        keypoints_3d=None,
    )


def _baseline(width_px):
    return BaselinePose(
        shoulder_width_px=width_px,
        head_lateral_tilt_deg=0.0,
        shoulder_y_delta_norm=0.0,
        sample_count=10,
        captured_ts=0.0,
    )


def test_metadata():
    ex = ChestShoulderStretch()
    assert ex.name == "chest_shoulder_stretch"
    assert ex.target.side is None
    assert [j.name for j in ex.target.joints] == ["shoulder_protraction_ratio"]
    assert CameraView.FRONT in ex.target.valid_views


def test_in_target_when_shoulders_widen_vs_baseline():
    ex = ChestShoulderStretch()
    f = _frame(112.0)
    in_target, _ = score_frame(ex.target, ex.measure(f, _baseline(100.0)))
    assert in_target is True


def test_out_of_target_when_shoulders_narrow():
    ex = ChestShoulderStretch()
    f = _frame(90.0)
    in_target, _ = score_frame(ex.target, ex.measure(f, _baseline(100.0)))
    assert in_target is False


def test_nan_and_out_of_target_when_no_baseline():
    ex = ChestShoulderStretch()
    f = _frame(112.0)
    measured = ex.measure(f, None)
    assert math.isnan(measured["shoulder_protraction_ratio"])
    in_target, _ = score_frame(ex.target, measured)
    assert in_target is False
