"""Left sidebar: brand, Home / Log, the ⚙ Setting panel and a minimize button.

The sidebar itself is Streamlit's own `st.sidebar`, which the user can resize by
dragging its right edge (the `=` handle). Collapse is done by hiding it with
CSS and swapping in a restore button in the main area. Streamlit's built-in
chevron keeps working either way, so if the `data-testid` selector ever drifts
the app degrades to "the collapse button does nothing visible", never to a
broken page.
"""

from __future__ import annotations

import streamlit as st

APP_NAME = "KlaiSen V2.1"
APP_TAGLINE = "Demo WebUI"

NAV_ITEMS = (
    ("home", "Home", "🏠"),
    ("log", "Log", "🗒️"),
)

# Layout settings the ⚙ panel exposes: (session_state key, label, min, max, step).
# `video_h` caps the camera / pose images (panels 1-2) and `video_w` is that
# column's grid weight (the other two columns stay at 1.5 / 0.9); `panel_h`
# sizes the skeleton / gauge charts (panels 3-4); `timeline_h` the strip.
SETTINGS = (
    ("video_h", "Video panels 1–2 height (px)", 120, 720, 10),
    ("video_w", "Video column width (×)", 1.0, 3.0, 0.1),
    ("panel_h", "Chart panels 3–4 height (px)", 120, 420, 10),
    ("timeline_h", "Timeline height (px)", 60, 220, 10),
)
# Defaults tuned on the demo laptop + projector (2026-08-30).
SETTINGS_DEFAULTS = {
    "video_h": 320,
    "video_w": 1.5,
    "panel_h": 310,
    "timeline_h": 100,
    "show_timeline": True,
}

_COLLAPSED_CSS = """<style>
[data-testid="stSidebar"] { display: none; }
[data-testid="stSidebarCollapsedControl"] { display: none; }
</style>"""


def sidebar_css(collapsed: bool) -> str:
    return _COLLAPSED_CSS if collapsed else "<style></style>"


def render() -> None:
    """Draw the rail (or the restore button when collapsed)."""
    st.markdown(sidebar_css(st.session_state["nav_collapsed"]), unsafe_allow_html=True)

    if st.session_state["nav_collapsed"]:
        if st.button("☰", key="nav_expand", help="Show navigation"):
            st.session_state["nav_collapsed"] = False
            st.rerun()
        return

    with st.sidebar:
        st.markdown(f"## {APP_NAME}")
        st.caption(APP_TAGLINE)
        st.divider()
        for key, label, icon in NAV_ITEMS:
            active = st.session_state["page"] == key
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{key}",
                width="stretch",
                type="primary" if active else "secondary",
            ):
                st.session_state["page"] = key
                st.rerun()
        st.divider()
        with st.expander("⚙  Setting", expanded=False):
            st.caption("Drag the sidebar's right edge to resize it.")
            for key, label, lo, hi, step in SETTINGS:
                st.slider(label, min_value=lo, max_value=hi, step=step, key=key)
            st.caption("Panels 1–2 (video) scale with the first two sliders.")
            st.checkbox("Show routine timeline", key="show_timeline")
        if st.button("◀  Minimize", key="nav_collapse", width="stretch"):
            st.session_state["nav_collapsed"] = True
            st.rerun()
