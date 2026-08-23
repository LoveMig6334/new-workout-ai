import numpy as np

from analysis.angles import L_SHOULDER, NOSE, R_SHOULDER
from engine.overlay import (
    H36M_BONES,
    SKELETON,
    draw_pose_overlay,
    h36m_joint_confidences,
)


def _frame():
    return np.zeros((240, 320, 3), dtype=np.uint8)


def _pose():
    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros((17,), dtype=np.float32)
    kps[NOSE] = (160, 60)
    kps[L_SHOULDER] = (120, 110)
    kps[R_SHOULDER] = (200, 110)
    scores[[NOSE, L_SHOULDER, R_SHOULDER]] = 0.9
    return kps, scores


def test_overlay_does_not_mutate_the_input_frame():
    frame = _frame()
    kps, scores = _pose()
    out = draw_pose_overlay(frame, kps, scores)
    assert frame.sum() == 0
    assert out.sum() > 0
    assert out.shape == frame.shape


def test_low_confidence_keypoints_are_not_drawn():
    kps, scores = _pose()
    scores[:] = 0.05
    out = draw_pose_overlay(_frame(), kps, scores)
    assert out.sum() == 0


def test_mirror_flips_the_drawn_geometry_horizontally():
    kps, scores = _pose()
    normal = draw_pose_overlay(_frame(), kps, scores, mirror=False)
    mirrored = draw_pose_overlay(_frame(), kps, scores, mirror=True)
    assert not np.array_equal(normal, mirrored)
    assert np.array_equal(normal, mirrored[:, ::-1])


def test_skeleton_indices_are_within_coco17():
    assert all(0 <= a < 17 and 0 <= b < 17 for a, b in SKELETON)
    assert all(0 <= a < 17 and 0 <= b < 17 for a, b in H36M_BONES)


def test_h36m_confidences_derive_from_coco_scores():
    scores = np.full((17,), 0.8, dtype=np.float32)
    scores[NOSE] = 0.2
    conf = h36m_joint_confidences(scores)
    assert conf.shape == (17,)
    assert conf[9] == np.float32(0.2)  # neck follows the nose
    assert conf[10] == np.float32(0.2)  # head follows the nose
