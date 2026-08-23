import numpy as np

from engine.overlay import H36M_BONES
from webui.components.rig3d import rig_figure


def _rig():
    rng = np.random.default_rng(0)
    return rng.normal(size=(17, 3)).astype(np.float32)


def test_none_rig_returns_a_figure_with_a_placeholder_annotation():
    fig = rig_figure(None, None)
    assert fig.layout.annotations
    assert "3D" in fig.layout.annotations[0].text


def test_full_confidence_draws_every_bone_plus_the_joint_cloud():
    conf = np.ones(17, dtype=np.float32)
    fig = rig_figure(_rig(), conf)
    assert len(fig.data) == len(H36M_BONES) + 1


def test_low_confidence_bones_are_dropped():
    conf = np.ones(17, dtype=np.float32)
    conf[3] = 0.05  # right ankle
    fig = rig_figure(_rig(), conf)
    dropped = sum(1 for a, b in H36M_BONES if 3 in (a, b))
    assert len(fig.data) == len(H36M_BONES) + 1 - dropped


def test_figure_hides_axes_for_a_clean_demo_look():
    fig = rig_figure(_rig(), np.ones(17, dtype=np.float32))
    assert fig.layout.scene.xaxis.visible is False
