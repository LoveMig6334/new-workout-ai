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
        timestamp=0.0,
        keypoints_2d=kps,
        scores=scores,
        frame_shape=(720, 1280),
        keypoints_3d=None,
    )


def test_front_hand_metadata():
    ex = FrontHandStretchLeft()
    assert ex.name == "front_hand_stretch_left"
    assert ex.target.side == "left"
    # arm_elevation was dropped in the 2026-06-11 re-tune (non-discriminating);
    # elbow extension is the only scored joint now.
    assert [j.name for j in ex.target.joints] == ["elbow_extension"]
    assert CameraView.FRONT in ex.target.valid_views


def test_back_hand_metadata():
    ex = BackHandStretchRight()
    assert ex.name == "back_hand_stretch_right"
    assert ex.target.side == "right"
    assert [j.name for j in ex.target.joints] == ["elbow_extension"]


def test_target_elbow_centered_on_observed_correct_pose():
    # Re-tuned to the validation correct-pose median: front ~125, back ~135.
    assert FrontHandStretchLeft().target.joints[0].target_deg == 125.0
    assert BackHandStretchLeft().target.joints[0].target_deg == 135.0


def test_in_target_when_elbow_near_observed_correct_angle():
    # wrist (270,170) over shoulder/elbow at y=100 gives elbow ~135 deg, which is
    # in-target for both front (125 +/- 35 -> 90..160) and back (135 +/- 35 -> 100..170).
    f = _frame((100.0, 100.0), (200.0, 100.0), (270.0, 170.0), side="left")
    for ex in (FrontHandStretchLeft(), BackHandStretchLeft()):
        in_target, _ = score_frame(ex.target, ex.measure(f))
        assert in_target is True, ex.name


def test_out_of_target_when_arm_sharply_bent():
    # wrist (130,170) gives elbow ~45 deg -> below both lower bounds.
    f = _frame((100.0, 100.0), (200.0, 100.0), (130.0, 170.0), side="left")
    ex = FrontHandStretchLeft()
    in_target, violations = score_frame(ex.target, ex.measure(f))
    assert in_target is False
    assert {v.name for v in violations} == {"elbow_extension"}


def test_front_and_back_share_metric_but_differ_in_text():
    fh, bh = FrontHandStretchLeft(), BackHandStretchLeft()
    f = _frame((100.0, 100.0), (200.0, 100.0), (300.0, 100.0), side="left")
    assert fh.measure(f) == bh.measure(f)  # identical measurement
    assert fh.display_th != bh.display_th  # different coaching text
