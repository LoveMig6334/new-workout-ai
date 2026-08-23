"""Home — all six pipeline stages on one page, each polling at its own rate."""

from __future__ import annotations

import streamlit as st

from webui.components.rig3d import rig_panel
from webui.components.video import camera_panel, pose_panel


def render(engine) -> None:
    if engine is None:
        st.info("Press **▶ Start** to load the models and begin the routine.")
        return

    @st.fragment(run_every=0.12)
    def _camera() -> None:
        camera_panel(engine.snapshot())

    @st.fragment(run_every=0.12)
    def _pose() -> None:
        pose_panel(engine.snapshot())

    @st.fragment(run_every=1.0)
    def _rig() -> None:
        rig_panel(engine.snapshot())

    _camera()
    # Pose panel with the 3-D rig *beside* it, in one row (spec §components).
    pose_col, rig_col = st.columns([2, 1])
    with pose_col:
        _pose()
    with rig_col:
        _rig()
