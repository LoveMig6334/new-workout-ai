"""Shared chrome for every pipeline-stage panel, so the six components read as
one system: title, status pill, and a latency/throughput badge."""

from __future__ import annotations

from contextlib import contextmanager

import streamlit as st

from webui.format import status_pill


@contextmanager
def stage_card(title: str, status: str = "idle", badge: str = ""):
    with st.container(border=True):
        head = st.columns([4, 2])
        emoji, label = status_pill(status)
        head[0].markdown(f"**{title}**")
        head[1].markdown(
            f"<div style='text-align:right'>{emoji} {label}"
            f"{' · <code>' + badge + '</code>' if badge else ''}</div>",
            unsafe_allow_html=True,
        )
        body = st.container()
        with body:
            yield body
