"""Left navigation rail: Home / Log, with a minimize button.

Collapse is done by hiding Streamlit's own sidebar with CSS and swapping in a
restore button in the main area. Streamlit's built-in chevron keeps working
either way, so if the `data-testid` selector ever drifts the app degrades to
"the collapse button does nothing visible", never to a broken page.
"""

from __future__ import annotations

import streamlit as st

NAV_ITEMS = (
    ("home", "Home", "🏠"),
    ("log", "Log", "🗒️"),
)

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
        st.markdown("### Workout AI")
        st.caption("Office-syndrome stretch coach")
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
        if st.button("◀  Minimize", key="nav_collapse", width="stretch"):
            st.session_state["nav_collapsed"] = True
            st.rerun()
