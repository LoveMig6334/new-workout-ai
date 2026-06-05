import numpy as np

from analysis.camera_view import CameraView
from analysis.rules_hold import score_frame
from analysis.types import PoseFrame
from exercises.front_hand_stretch import FrontHandStretchLeft, FrontHandStretchRight  # noqa: F401
from exercises.back_hand_stretch import BackHandStretchLeft, BackHandStretchRight


def _frame(sh, el, wr, side="left"):
    kps = np.zeros((17, 2), dtype=np.float32)
    if side == "left":
        kps[5], kps[7], kps[9] = sh, el, wr
    else:
        kps[6], kps[8], kps[10] = sh, el, wr
    scores = np.ones(17, dtype=np.float32)
    return PoseFrame(
        timestamp=0.0, keypoints_2d=kps, scores=scores,
        frame_shape=(720, 1280), keypoints_3d=None,
    )


def test_front_hand_metadata():
    ex = FrontHandStretchLeft()
    assert ex.name == "front_hand_stretch_left"
    assert ex.target.side == "left"
    assert [j.name for j in ex.target.joints] == ["elbow_extension", "arm_elevation"]
    assert CameraView.FRONT in ex.target.valid_views


def test_back_hand_metadata():
    ex = BackHandStretchRight()
    assert ex.name == "back_hand_stretch_right"
    assert ex.target.side == "right"
    assert [j.name for j in ex.target.joints] == ["elbow_extension", "arm_elevation"]


def test_in_target_when_arm_straight_and_horizontal():
    # shoulder->elbow->wrist colinear horizontal: elbow ~180, elevation ~90
    f = _frame((100.0, 100.0), (200.0, 100.0), (300.0, 100.0), side="left")
    for ex in (FrontHandStretchLeft(), BackHandStretchLeft()):
        in_target, _ = score_frame(ex.target, ex.measure(f))
        assert in_target is True, ex.name


def test_out_of_target_when_arm_bent_and_hanging():
    # bent + hanging: elbow ~90, elevation ~0 -> both joints fail
    f = _frame((100.0, 100.0), (100.0, 200.0), (200.0, 200.0), side="left")
    ex = FrontHandStretchLeft()
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert {v.name for v in violations} == {"elbow_extension", "arm_elevation"}


def test_front_and_back_share_metric_but_differ_in_text():
    fh, bh = FrontHandStretchLeft(), BackHandStretchLeft()
    f = _frame((100.0, 100.0), (200.0, 100.0), (300.0, 100.0), side="left")
    assert fh.measure(f) == bh.measure(f)          # identical measurement
    assert fh.display_th != bh.display_th           # different coaching text
