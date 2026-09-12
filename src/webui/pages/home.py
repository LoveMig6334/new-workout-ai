"""Home — the 5 pipeline steps on one screen (no scrolling) plus the routine
timeline tracker underneath.

Grid (matches the KlaiSen V2.1 mock-up):

    ┌ 1 Camera input ─┐ ┌ 3 2D skeleton ──┐ ┌ 5 Local LLM ┐
    ├ 2 Pose estimate ┤ ├ 4 Angle measure ┤ ├   Voice TTS ┤
    └─────────────────┘ └─────────────────┘ └─────────────┘
    ┌ Routine timeline ─────────────────────────── ▶ Play ┐

Poll rates: the camera panel reruns at 30 Hz and the pose panel at 15 Hz —
Streamlit ships each frame as a new media URL, and with `runner.postScriptGC`
off a fragment rerun costs ~10-20 ms of GIL, so the browser shows ~26 / ~15 fps
while the engine keeps its ~28 fps (measured, see
docs/perf/2026-08-30-streamlit-gc-stall.md "Displayed fps"). The old 0.3 s /
0.5 s rates were chosen when every rerun carried a 100 ms GC and made the
"30 fps" camera look like a 3 fps slideshow. The angle panel polls at 4 Hz
(0.25 s, up from 0.75 s): the engine now measures the tilt on every frame, not
only during HOLD, and the gauge is the real-time readout of that measurement.
The remaining panels (skeleton, LLM, voice, timeline) change far less often and
keep their own rates. The video panels inline each JPEG as a `data:` URL — see
`webui/components/video.py::jpeg_data_url` for why a media-manager URL blinks.

Sizes come from the ⚙ Setting panel (session_state): `video_h` / `video_w`
scale panels 1-2 (image height cap + column weight), `panel_h` the chart panels
3-4, `timeline_h` the strip, `show_timeline` hides it — so the grid can be
fitted to the projector without touching code.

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

from webui.components.audio_panel import audio_panel
from webui.components.llm_panel import llm_panel
from webui.components.scoring import scoring_panel
from webui.components.skeleton2d import skeleton_panel
from webui.components.timeline import timeline_panel
from webui.components.video import camera_panel, pose_panel

# Column weights: the video column's weight is the user's `video_w` setting;
# the chart and text columns are fixed.
GRID_FIXED = (1.5, 0.9)


def grid(video_w: float) -> list[float]:
    return [float(video_w), *GRID_FIXED]


def render(engine) -> None:
    if engine is None:
        st.info("Press **▶ Start** to load the models and begin the routine.")
        return

    panel_h = int(st.session_state["panel_h"])
    timeline_h = int(st.session_state["timeline_h"])

    @st.fragment(run_every=0.033)
    def _camera() -> None:
        camera_panel(engine.snapshot())

    @st.fragment(run_every=0.066)
    def _pose() -> None:
        pose_panel(engine.snapshot())

    @st.fragment(run_every=0.2)
    def _skeleton() -> None:
        skeleton_panel(engine.snapshot(), height=panel_h)

    @st.fragment(run_every=0.25)
    def _scoring() -> None:
        scoring_panel(engine.snapshot(), height=int(panel_h * 0.8))

    @st.fragment(run_every=2.0)
    def _llm() -> None:
        llm_panel(engine.snapshot())

    @st.fragment(run_every=2.0)
    def _voice() -> None:
        audio_panel(engine.snapshot(), engine.session().audio_dir)

    @st.fragment(run_every=1.5)
    def _timeline() -> None:
        timeline_panel(engine, engine.snapshot(), time.monotonic(), height=timeline_h)

    # Every `run_every` fragment is the ONLY child of a plain container the
    # *main script* owns — load-bearing, see the module docstring.
    col_video, col_geom, col_text = st.columns(grid(st.session_state["video_w"]))
    with col_video:
        with st.container():
            _camera()
        with st.container():
            _pose()
    with col_geom:
        with st.container():
            _skeleton()
        with st.container():
            _scoring()
    with col_text:
        with st.container():
            _llm()
        with st.container():
            _voice()

    if st.session_state["show_timeline"]:
        with st.container():
            _timeline()
