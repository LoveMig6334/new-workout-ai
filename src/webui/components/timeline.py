"""The routine timeline tracker — separate from the 5 pipeline steps.

Shows what *will* happen across one exercise (countdown, hold, switch sides,
summary) with the completed part filled in, the active segment's progress, and
every dynamic event — spoken cue, coaching line, drift, bad framing — pinned
where it actually landed. Its ▶ Play / ⏸ Pause button drives the real routine
(`engine.begin_routine()` / `pause()` / `resume()`), so the flow of the real
exercise can be stepped through from here.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from engine.events import EventKind
from engine.timeline import merge_timeline, timeline_duration_s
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


def timeline_figure(rows, total_s: float, height: int = 140) -> go.Figure:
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
        height=int(height),
        margin=dict(l=8, r=8, t=4, b=22),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, total_s],
            ticksuffix="s",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
        ),
        yaxis=dict(visible=False),
    )
    return fig


def play_button_label(status: str, t0, paused: bool) -> str:
    """What the transport button should say for the engine's current state."""
    if t0 is None:
        return "▶ Play" if status == "ready" else "▶ Play (load models first)"
    return "▶ Resume" if paused else "⏸ Pause"


def on_play_pause(engine, snapshot) -> None:
    """Play starts the real routine; afterwards the button toggles the engine's
    routine clock. Inert until the models are loaded."""
    r = snapshot.routine
    if r.t0 is None:
        if snapshot.status == "ready":
            engine.begin_routine()
    elif r.paused:
        engine.resume()
    else:
        engine.pause()


def next_line(rows) -> str:
    nxt = upcoming(rows, limit=1)
    if not nxt:
        return "ถัดไป: — จบรายการแล้ว —"
    row = nxt[0]
    return (
        f"ถัดไป: {fmt_clock(row.entry.offset_s)} · {row.entry.label_th} "
        f"({row.entry.label_en})"
    )


def timeline_panel(engine, snapshot, now: float, height: int = 110) -> None:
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
    paused = snapshot.routine.paused
    with st.container(border=True):
        head = st.columns([3, 2, 1.2])
        head[0].markdown("**Routine timeline**")
        emoji, label = (
            ("⏸", "Paused")
            if paused
            else (("🟢", "Active") if active else ("⚪", "Pending"))
        )
        head[1].markdown(
            f"<div style='text-align:right'>{emoji} {label} · <code>{badge}</code></div>",
            unsafe_allow_html=True,
        )
        with head[2]:
            disabled = t0 is None and snapshot.status != "ready"
            if st.button(
                play_button_label(snapshot.status, t0, paused),
                key="tl_play",
                width="stretch",
                disabled=disabled,
            ):
                on_play_pause(engine, snapshot)
                st.rerun()
        st.plotly_chart(
            timeline_figure(rows, total, height=height),
            width="stretch",
            key="timeline",
        )
        foot = st.columns([1, 2])
        foot[0].markdown(
            f"**ตอนนี้:** {phase_th(snapshot.routine.phase)}"
            + (f" · {snapshot.routine.side}" if snapshot.routine.side else "")
            + (f" · {active.entry.label_th} {active.progress:.0%}" if active else "")
        )
        foot[1].markdown(
            f"<div style='text-align:right'>{next_line(rows)}</div>",
            unsafe_allow_html=True,
        )
