import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from exercises.shoulder_stretch import ShoulderStretchLeft, ShoulderStretchRight


def _frame(l_sh, r_sh, l_el, r_el):
    kps = np.zeros((17, 2), dtype=np.float32)
    kps[5], kps[6], kps[7], kps[8] = l_sh, r_sh, l_el, r_el
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0,
        keypoints_2d=kps,
        scores=scores,
        frame_shape=(720, 1280),
        keypoints_3d=None,
    )


def test_metadata():
    ex = ShoulderStretchLeft()
    assert ex.name == "shoulder_stretch_left"
    assert ex.target.side == "left"
    assert ex.target.hold_seconds == 25.0
    assert [j.name for j in ex.target.joints] == ["cross_body_adduction"]
    assert CameraView.SIDE not in ex.target.valid_views


def test_measure_returns_declared_joint():
    ex = ShoulderStretchLeft()
    f = _frame((100.0, 200.0), (200.0, 200.0), (180.0, 200.0), (200.0, 300.0))
    assert set(ex.measure(f).keys()) == {"cross_body_adduction"}


def test_in_target_when_left_arm_across_chest():
    ex = ShoulderStretchLeft()
    f = _frame((100.0, 200.0), (200.0, 200.0), (180.0, 200.0), (200.0, 300.0))
    in_target, _ = score_frame(ex.target, ex.measure(f))
    assert in_target is True


def test_out_of_target_when_left_arm_hanging():
    ex = ShoulderStretchLeft()
    f = _frame((100.0, 200.0), (200.0, 200.0), (100.0, 300.0), (200.0, 300.0))
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert violations[0].name == "cross_body_adduction"


def test_right_side_uses_right_arm():
    ex = ShoulderStretchRight()
    assert ex.name == "shoulder_stretch_right"
    assert ex.target.side == "right"
    f = _frame((100.0, 200.0), (200.0, 200.0), (100.0, 300.0), (120.0, 200.0))
    in_target, _ = score_frame(ex.target, ex.measure(f))
    assert in_target is True
