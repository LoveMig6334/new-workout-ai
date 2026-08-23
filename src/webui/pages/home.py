"""Home — all six pipeline stages on one page, each polling at its own rate.

**Never call a `run_every` fragment as a bare sibling of other elements.** Each
one must be the only child of a container the main script itself created (a
plain `st.container()` or a column). Streamlit drops a fragment's still-unsent
deltas from the browser queue whenever that fragment is about to rerun
(`ForwardMsgQueue.clear(fragment_ids_this_run=…)`). If the fragment's own
container block is a *sibling* of later elements, that drop punches a hole in
the delta stream: the browser is handed child index N+1 of a block that still
only has N children, the frontend throws "Bad delta path index …" inside a
React commit, and the whole app unmounts — a hard freeze plus a websocket
teardown traceback on the server. Owning the container in the main script keeps
every root-level `add_block` un-droppable (main-script deltas carry no fragment
id), so the fragment can only ever be re-sent at index 0 of its own parent.
Covered by `tests/webui/test_fragment_containers.py`.
"""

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

    @st.fragment(run_every=0.3)
    def _camera() -> None:
        camera_panel(engine.snapshot())

    @st.fragment(run_every=0.5)
    def _pose() -> None:
        pose_panel(engine.snapshot())

    @st.fragment(run_every=3.0)
    def _rig() -> None:
        rig_panel(engine.snapshot())

    @st.fragment(run_every=0.75)
    def _scoring() -> None:
        scoring_panel(engine.snapshot())

    @st.fragment(run_every=2.0)
    def _feedback() -> None:
        snapshot = engine.snapshot()
        left, right = st.columns(2)
        with left:
            llm_panel(snapshot)
        with right:
            audio_panel(snapshot, engine.session().audio_dir)

    @st.fragment(run_every=6.0)
    def _archive() -> None:
        # Slower than `_feedback` so replaying a clip is not interrupted; reads
        # `engine.clips()` itself rather than taking them as an argument.
        audio_archive(engine.clips(), engine.session().audio_dir)

    @st.fragment(run_every=1.5)
    def _timeline() -> None:
        timeline_panel(engine, engine.snapshot(), time.monotonic())

    # Every `run_every` fragment is called as the ONLY child of a plain
    # container the *main script* owns. This is load-bearing, not cosmetic —
    # see the module docstring above. `_pose`/`_rig` already satisfy it: each is
    # the only child of a main-script column.
    with st.container():
        _camera()
    # Pose panel with the 3-D rig *beside* it, in one row (spec §components).
    pose_col, rig_col = st.columns([2, 1])
    with pose_col:
        _pose()
    with rig_col:
        _rig()
    with st.container():
        _scoring()
    with st.container():
        _feedback()
    with st.container():
        _archive()
    with st.container():
        _timeline()
