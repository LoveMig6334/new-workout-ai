"""Log — the full event stream, angle history, per-set scores and audio archive,
for the live run or any previous one under `runs/`."""

from __future__ import annotations

import streamlit as st

from engine.session import SessionPaths
from webui.components.audio_panel import clip_label, player
from webui.logdata import event_rows, filter_rows, load_session, metrics_frame
from webui.runtime import _runs_dir


def render(engine) -> None:
    sessions = SessionPaths.list_sessions(_runs_dir())
    live_id = engine.session().session_id if engine is not None else None
    options = ["▶ live"] if engine is not None else []
    options += [s.session_id for s in sessions if s.session_id != live_id]
    if not options:
        st.info("No sessions yet. Start a routine on the Home page.")
        return

    choice = st.selectbox("Session", options=options, key="log_session")

    if choice == "▶ live":
        _render_live(engine)
    else:
        session = next(s for s in sessions if s.session_id == choice)
        _render_recorded(session)


def _render_live(engine) -> None:
    # `log_seq`/`log_events` accumulate across reruns so the 1 s fragment below
    # only pulls the events newer than the last tick. Both are process-global
    # session_state keys, but a new engine (Stop -> Start, or a fresh engine
    # built without a Stop) starts its own EventLog back at seq 0 — without
    # this reset the accumulator keeps the previous engine's stale rows and
    # silently stalls until the new engine's event count exceeds the old
    # engine's. Keyed on engine identity rather than `session().session_id`:
    # FakeEngine always reports the same "fake-session" id, so identity is the
    # only signal that reliably distinguishes one engine build from the next.
    # The session id is checked too: a phone that disconnects starts a new
    # session on the same engine.
    session = engine.session()
    if (
        st.session_state.get("log_engine") is not engine
        or st.session_state.get("log_live_id") != session.session_id
    ):
        st.session_state["log_engine"] = engine
        st.session_state["log_live_id"] = session.session_id
        st.session_state["log_seq"] = 0
        st.session_state["log_events"] = []

    @st.fragment(run_every=1.0)
    def _body() -> None:
        # Incremental: only the events newer than `log_seq` are pulled each tick
        # and appended to the accumulated list in session_state.
        new = engine.events_since(st.session_state["log_seq"])
        if new:
            st.session_state["log_events"].extend(event_rows(new))
            st.session_state["log_seq"] = new[-1].seq
        rows = st.session_state["log_events"]
        frame = metrics_frame(engine.metrics().rows())
        set_scores = engine.snapshot().scoring.set_scores
        _render_body(rows, frame, engine.clips(), {}, session, set_scores)

    # Own the fragment's container from the main script so its deltas can never
    # be dropped out from under the sibling that follows it — see the
    # `webui/pages/home.py` docstring for the failure this prevents.
    with st.container():
        _body()
    # Downloads sit outside the 1 s fragment: a download_button re-reads its
    # file on every render, and the files grow for the whole routine.
    _render_downloads(session)


def _render_recorded(session) -> None:
    data = load_session(session)
    _render_body(
        data["events"],
        data["metrics"],
        data["clips"],
        data["manifest"],
        session,
        tuple(data["manifest"].get("set_scores", ())),
    )
    _render_downloads(session)


def _render_body(rows, frame, clips, manifest, session, set_scores=()) -> None:
    top = st.columns(4)
    top[0].metric("Events", len(rows))
    top[1].metric("Metric samples", len(frame))
    top[2].metric("Audio clips", len(clips))
    top[3].metric("Overall", manifest.get("overall", "—"))

    if set_scores:
        st.markdown(
            "**Per-set scores:** "
            + " · ".join(f"{i + 1}: **{v}**" for i, v in enumerate(set_scores))
        )
    if manifest.get("summary_th"):
        st.info(manifest["summary_th"])

    st.subheader("Angle history")
    if frame.empty:
        st.caption("No measurements recorded yet.")
    else:
        st.line_chart(
            frame.set_index("t")[["tilt_deg", "target_deg", "upper", "lower"]],
            height=280,
        )
        st.caption(
            "measured head_lateral_tilt against the target and its tolerance band"
        )

    st.subheader("Events")
    stages = sorted({r["stage"] for r in rows})
    kinds = sorted({r["kind"] for r in rows})
    filters = st.columns([2, 2, 3])
    picked_stages = filters[0].multiselect("Stage", stages, key="log_stages")
    picked_kinds = filters[1].multiselect("Kind", kinds, key="log_kinds")
    query = filters[2].text_input("Search", key="log_query", placeholder="text…")
    filtered = filter_rows(rows, picked_stages, picked_kinds, query)
    st.dataframe(filtered, width="stretch", height=340, hide_index=True)

    st.subheader("Audio archive")
    if not clips:
        st.caption("No clips archived for this session.")
    for clip in reversed(list(clips)):
        with st.expander(clip_label(clip)):
            player(clip, session.audio_dir)  # relative path -> audio_dir, MIME set
            st.code(str(clip.resolve(session.audio_dir)), language="text")


def _render_downloads(session) -> None:
    """Rendered once per page run, outside any fragment. Files are read once
    per page render (not once per second, since this sits outside the 1 s
    fragment above) — `read_bytes()` still runs eagerly on every full rerun, a
    missing artifact just hides its button instead of raising."""
    st.subheader("Downloads")
    dl = st.columns(3)
    artifacts = (
        (dl[0], "events.jsonl", session.events_path),
        (dl[1], "metrics.csv", session.metrics_path),
        (dl[2], "manifest.json", session.manifest_path),
    )
    for col, label, path in artifacts:
        if path.exists():
            col.download_button(
                label,
                path.read_bytes(),
                file_name=f"{session.session_id}-{label}",
                key=f"dl_{label}",
            )
