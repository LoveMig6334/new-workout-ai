"""Component 6: the whole-routine timeline.

Shows what *will* happen across one exercise (countdown, hold, switch sides,
summary) with the completed part filled in, the active segment's progress, and
every dynamic event — spoken cue, coaching line, drift, bad framing — pinned
where it actually landed.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from engine.events import EventKind
from engine.timeline import merge_timeline, timeline_duration_s
from webui.components.stage_card import stage_card
from webui.format import fmt_clock, phase_th

_STATUS_COLOR = {
    "done": "#2f6f5e",
    "active": "#4cc9b0",
    "pending": "#3a3f4b",
}
_KIND_ALPHA = {"countdown": 0.75, "hold": 1.0, "transition": 0.55, "summary": 0.7}

_MARKER_SYMBOL = {
    EventKind.TTS_CUE.value: "🔊",
    EventKind.TTS_SPEAK.value: "💬",
    EventKind.LLM_RESULT.value: "🧠",
    EventKind.DRIFT.value: "⚠️",
    EventKind.VIEW_INVALID.value: "📐",
    EventKind.SET_COMPLETE.value: "🏁",
}


def marker_symbol(kind: str) -> str:
    return _MARKER_SYMBOL.get(kind, "•")


def upcoming(rows, limit: int = 3) -> list:
    return [r for r in rows if r.status == "pending"][:limit]


def timeline_figure(rows, total_s: float) -> go.Figure:
    fig = go.Figure()

    def _bar(e, x, base, color, name):
        return go.Bar(
            x=[x],
            y=["routine"],
            base=[base],
            orientation="h",
            marker=dict(
                color=color,
                opacity=_KIND_ALPHA.get(e.kind, 0.8),
                line=dict(color="rgba(255,255,255,0.15)", width=1),
            ),
            hovertemplate=(
                f"{e.label_en}<br>{e.label_th}<br>"
                f"{e.offset_s:.0f}s → {e.offset_s + e.duration_s:.0f}s"
                "<extra></extra>"
            ),
            showlegend=False,
            name=name,
            width=0.55,
        )

    for row in rows:
        e = row.entry
        if row.status == "active":
            # Filled part grows with progress; the dim remainder keeps the
            # segment's footprint so the strip never looks shorter than it is.
            filled = e.duration_s * row.progress
            fig.add_trace(_bar(e, filled, e.offset_s, _STATUS_COLOR["active"], e.key))
            fig.add_trace(
                _bar(
                    e,
                    e.duration_s - filled,
                    e.offset_s + filled,
                    _STATUS_COLOR["pending"],
                    f"{e.key}_remaining",
                )
            )
        else:
            fig.add_trace(
                _bar(e, e.duration_s, e.offset_s, _STATUS_COLOR[row.status], e.key)
            )

    marks = [(m, r) for r in rows for m in r.markers]
    if marks:
        fig.add_trace(
            go.Scatter(
                x=[m.offset_s for m, _ in marks],
                y=["routine"] * len(marks),
                mode="markers",
                marker=dict(size=11, color="#f7d774", symbol="diamond"),
                text=[f"{marker_symbol(m.kind)} {m.label}" for m, _ in marks],
                hovertemplate="%{text}<br>%{x:.1f}s<extra></extra>",
                showlegend=False,
            )
        )

    fig.update_layout(
        barmode="overlay",  # bars carry their own `base`, so overlay == stacked
        height=140,
        margin=dict(l=8, r=8, t=8, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, total_s],
            title="seconds into the routine",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
        ),
        yaxis=dict(visible=False),
    )
    return fig


def timeline_panel(engine, snapshot, now: float) -> None:
    entries = engine.timeline()
    total = timeline_duration_s(entries)
    t0 = snapshot.routine.t0
    rows = merge_timeline(
        entries,
        engine.events_since(0) if t0 is not None else [],
        t0=t0 if t0 is not None else now,
        now=now,
    )
    active = next((r for r in rows if r.status == "active"), None)
    badge = f"{fmt_clock(snapshot.elapsed_s)} / {fmt_clock(total)}"
    with stage_card("6 · Routine timeline", "active" if active else "pending", badge):
        st.plotly_chart(
            timeline_figure(rows, total),
            width="stretch",
            key="timeline",
        )
        cols = st.columns([2, 3])
        with cols[0]:
            st.markdown(
                f"**ตอนนี้:** {phase_th(snapshot.routine.phase)}"
                + (f" · {snapshot.routine.side}" if snapshot.routine.side else "")
            )
            if active is not None:
                st.progress(active.progress, text=active.entry.label_th)
        with cols[1]:
            st.markdown("**ถัดไป**")
            nxt = upcoming(rows)
            if not nxt:
                st.caption("— จบรายการแล้ว —")
            for row in nxt:
                st.caption(
                    f"{fmt_clock(row.entry.offset_s)} · {row.entry.label_th} "
                    f"({row.entry.label_en})"
                )
