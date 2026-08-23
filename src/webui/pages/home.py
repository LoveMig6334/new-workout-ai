"""Home — all six pipeline stages on one page. Filled in by Tasks 11-13."""

from __future__ import annotations

import streamlit as st


def render(engine) -> None:
    if engine is None:
        st.info("Press **▶ Start** to load the models and begin the routine.")
        return
    st.caption("Pipeline panels are added in Tasks 11-13.")
