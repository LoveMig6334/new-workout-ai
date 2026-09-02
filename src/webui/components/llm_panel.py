"""Step 5a: the on-device LLM that writes the Thai coaching message."""

from __future__ import annotations

import streamlit as st

from webui.components.stage_card import stage_card
from webui.format import fmt_ms


def llm_panel(snapshot) -> None:
    llm = snapshot.llm
    status = "active" if llm.busy else ("ok" if llm.results else "pending")
    with stage_card("5 · Local LLM", status, fmt_ms(llm.last_latency_ms)):
        st.caption(
            f"{llm.model} · submitted {llm.submits} · answered {llm.results} · drop-stale"
        )
        if llm.last_text:
            st.markdown(f"### “{llm.last_text}”")
        else:
            st.caption("The first coaching line appears a few seconds into the hold.")
        if llm.last_prompt:
            with st.expander(f"Prompt sent ({llm.last_kind})", expanded=False):
                st.code(llm.last_prompt, language="text")
