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

from webui import nav, runtime  # noqa: E402
from webui.pages import home, log  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="Workout AI — Stretch Coach Demo",
        page_icon="🧘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    runtime.init_state()
    nav.render()
    engine = runtime.render_control_bar()
    st.divider()
    if st.session_state["page"] == "log":
        log.render(engine)
    else:
        home.render(engine)


main()
