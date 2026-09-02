"""Streamlit entry point.

Run with:  uv run streamlit run src/webui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The Streamlit script is executed by path, not as a package, so `src/` is not on
# sys.path yet. Mirrors tests/conftest.py.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st  # noqa: E402

from webui import nav, runtime, theme  # noqa: E402
from webui.pages import home, log  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title=f"{nav.APP_NAME} — {nav.APP_TAGLINE}",
        page_icon="🧘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    runtime.init_state()
    st.markdown(theme.page_css(st.session_state["video_h"]), unsafe_allow_html=True)
    nav.render()
    engine = runtime.render_control_bar()
    if st.session_state["page"] == "log":
        log.render(engine)
    else:
        home.render(engine)


main()
