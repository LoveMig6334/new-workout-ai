"""Home — all six pipeline stages on one page, each polling at its own rate."""

from __future__ import annotations

import time

import streamlit as st

from webui.components.audio_panel import audio_archive, audio_panel
from webui.components.llm_panel import llm_panel
from webui.components.rig3d import rig_panel
from webui.components.scoring import scoring_panel
from webui.components.timeline import timeline_panel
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

    @st.fragment(run_every=0.25)
    def _scoring() -> None:
        scoring_panel(engine.snapshot())

    @st.fragment(run_every=0.6)
    def _feedback() -> None:
        snapshot = engine.snapshot()
        left, right = st.columns(2)
        with left:
            llm_panel(snapshot)
        with right:
            audio_panel(snapshot, engine.session().audio_dir)

    @st.fragment(run_every=2.0)
    def _archive() -> None:
        # Slower than `_feedback` so replaying a clip is not interrupted; reads
        # `engine.clips()` itself rather than taking them as an argument.
        audio_archive(engine.clips(), engine.session().audio_dir)

    @st.fragment(run_every=0.4)
    def _timeline() -> None:
        timeline_panel(engine, engine.snapshot(), time.monotonic())

    _camera()
    # Pose panel with the 3-D rig *beside* it, in one row (spec §components).
    pose_col, rig_col = st.columns([2, 1])
    with pose_col:
        _pose()
    with rig_col:
        _rig()
    _scoring()
    _feedback()
    _archive()
    _timeline()
