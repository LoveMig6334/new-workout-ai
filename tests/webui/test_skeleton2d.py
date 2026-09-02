import numpy as np

from engine.overlay import SKELETON
from webui.components.skeleton2d import skeleton_figure


def _pose():
    rng = np.random.default_rng(0)
    kps = rng.uniform(50, 400, size=(17, 2)).astype(np.float32)
    return kps, np.ones(17, dtype=np.float32)


def test_missing_keypoints_show_a_placeholder():
    fig = skeleton_figure(None, None, 640, 480)
    assert fig.layout.annotations and "keypoints" in fig.layout.annotations[0].text


def test_full_confidence_draws_every_bone_shoulders_tilt_and_joints():
    kps, conf = _pose()
    fig = skeleton_figure(kps, conf, 640, 480)
    # bones + shoulder line + tilt reference + one joint cloud
    assert len(fig.data) == len(SKELETON) + 3


def test_low_confidence_joints_drop_their_bones_and_marker():
    kps, conf = _pose()
    conf[9] = 0.05  # left wrist -> the (7, 9) bone goes
    fig = skeleton_figure(kps, conf, 640, 480)
    assert len(fig.data) == len(SKELETON) + 3 - 1
    joints = fig.data[-1]
    assert len(joints.x) == 16


def test_mirrored_x_matches_the_selfie_view():
    kps, conf = _pose()
    fig = skeleton_figure(kps, conf, 640, 480, mirror=True)
    joints = fig.data[-1]
    assert np.allclose(sorted(joints.x), sorted(640 - kps[:, 0]))
    plain = skeleton_figure(kps, conf, 640, 480, mirror=False).data[-1]
    assert np.allclose(sorted(plain.x), sorted(kps[:, 0]))


def test_axes_use_image_coordinates_y_down_and_are_hidden():
    kps, conf = _pose()
    fig = skeleton_figure(kps, conf, 640, 480)
    assert fig.layout.xaxis.visible is False
    assert tuple(fig.layout.yaxis.range) == (480, 0)
