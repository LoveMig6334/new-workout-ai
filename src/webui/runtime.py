"""Engine ownership + the session control bar.

The engine is a `st.cache_resource` singleton keyed on the config that produced
it, so Streamlit's reruns never reload 6 GB of weights. Set
`WORKOUT_UI_ENGINE=fake` to swap in FakeEngine (UI tests, rehearsal).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import streamlit as st

from engine.engine import EngineConfig, PipelineEngine
from webui.format import fmt_clock, status_pill
from webui.nav import SETTINGS_DEFAULTS

log = logging.getLogger(__name__)

ENGINE_ENV = "WORKOUT_UI_ENGINE"
RUNS_DIR_ENV = "WORKOUT_RUNS_DIR"

# Only neck stretch is implemented. The other five are listed (greyed out, as a
# "coming soon" caption under the picker) so the roadmap is visible during the
# demo. Thai names come from the exercise registry's `display_th`; the picker
# itself only offers the enabled entries.
EXERCISE_CHOICES = (
    ("neck_stretch", "ยืดคอ (Neck stretch)", True),
    ("neck_flexion_stretch", "ก้มคอไปด้านหน้า (Neck flexion)", False),
    ("shoulder_stretch", "ยืดไหล่ (Shoulder)", False),
    ("chest_shoulder_stretch", "ยืดอกและไหล่ (Chest / shoulder)", False),
    ("front_hand_stretch", "ยืดข้อมือด้านหน้า (Front hand)", False),
    ("back_hand_stretch", "ยืดข้อมือด้านหลัง (Back hand)", False),
)


LANGUAGE_LABELS = {"th": "ไทย", "en": "English"}


def _runs_dir() -> Path:
    return Path(os.getenv(RUNS_DIR_ENV, "runs"))


def _config_from_state() -> EngineConfig:
    return EngineConfig(
        source=st.session_state["source"],
        url=st.session_state["ip_url"] or None,
        rotate=(
            int(st.session_state["ip_rotate"])
            if st.session_state["source"] == "ip"
            else 0
        ),
        tts=st.session_state["tts"],
        language=st.session_state["language"],
        exercise_key=st.session_state["exercise_key"],
        enable_3d=st.session_state["enable_3d"],
        runs_dir=_runs_dir(),
    )


# Process-wide registry of every engine `get_engine()` has built, tracked
# independently of `session_state`. `st.cache_resource` is a process-wide
# singleton but `session_state` is per browser session: a page reload gives a
# fresh session with `engine=None` while the cached engine keeps running.
# Without this registry, `release_engine()` on that fresh session would see
# `engine is None`, skip `stop()`, and only clear the cache — orphaning a live
# engine (camera + ~6 GB of weights + three daemon threads). One engine at a
# time is the expected shape for this demo app (not a pool), so a flat list
# that `release_engine()` fully drains is enough.
_live_engines: list = []


@st.cache_resource(show_spinner=False)
def get_engine(kind: str, runs_dir: str):
    """One engine per (kind, runs dir). The cache key is deliberately *not* the
    full config: the engine is a process-wide singleton holding 6 GB of weights,
    and `release_engine()` clears it before a new config can be built. The
    config itself is read from session_state at build time. Started eagerly so
    model loading overlaps with the user reading the page."""
    cfg = _config_from_state()
    if kind == "fake":
        from engine.fake import FakeEngine

        engine = FakeEngine(config=cfg, runs_dir=Path(runs_dir))
    else:
        engine = PipelineEngine(cfg)
    engine.start()
    _live_engines.append(engine)
    if cfg.source == "phone":
        attach_phone_gateway(engine, cfg.stream_port)
    return engine


def attach_phone_gateway(engine, port: int) -> bool:
    """Point the mobile gateway's downlink + controls at `engine`, so the phone
    sees the routine state and its ▶/⏸ drive this engine. The gateway is a
    process singleton that outlives engines (the phone stays connected across
    Stop → Start). Never raises: if the port cannot be bound, the engine's own
    camera load step reports the actionable error."""
    try:
        from mobile.gateway import get_gateway

        gw = get_gateway(port)
        gw.attach(engine.snapshot, engine.events_since, engine)
        # A phone that asked for audio (hello "audio": true) plays the coach's
        # voice; otherwise send_audio returns None and the Mac plays it.
        set_sink = getattr(engine, "set_audio_sink", None)
        if set_sink is not None:
            set_sink(gw.send_audio)
    except Exception as exc:  # pragma: no cover - port clash; engine reports it
        log.warning("mobile gateway not attached: %s", exc)
        return False
    return True


def detach_phone_gateway() -> None:
    """Stop pushing state from a released engine. Leaves the socket — and the
    phone's connection — up; never starts a gateway just to detach it."""
    from mobile.gateway import current_gateway

    gw = current_gateway()
    if gw is not None:
        gw.detach()


def init_state() -> None:
    st.session_state.setdefault("page", "home")
    st.session_state.setdefault("nav_collapsed", False)
    st.session_state.setdefault("source", "webcam")
    st.session_state.setdefault("ip_url", "")
    # A phone held upright streams its landscape sensor frame, so the person
    # arrives sideways. 270° (= 90° counter-clockwise) is what the IP Webcam
    # app's default portrait orientation needs — 90° came out upside-down on
    # the demo phone. Adjust in the bar if a different phone disagrees.
    st.session_state.setdefault("ip_rotate", 270)
    st.session_state.setdefault("tts", "voxcpm")
    st.session_state.setdefault("language", "th")
    st.session_state.setdefault("exercise_key", "neck_stretch")
    st.session_state.setdefault("enable_3d", False)  # MotionBERT is out of the demo
    st.session_state.setdefault("engine", None)
    st.session_state.setdefault("last_status", "idle")
    st.session_state.setdefault("log_seq", 0)
    st.session_state.setdefault("log_events", [])
    st.session_state.setdefault("log_engine", None)
    for key, value in SETTINGS_DEFAULTS.items():
        st.session_state.setdefault(key, value)


def current_engine():
    return st.session_state.get("engine")


def release_engine() -> None:
    """Stop and drop every engine `get_engine()` has ever built in this
    process, not just the one (if any) referenced by this browser session's
    `session_state`. See `_live_engines` above: session_state can lag or miss
    the live engine entirely (browser reload), and trusting it there leaves a
    running engine orphaned instead of stopped."""
    st.session_state["engine"] = None
    detach_phone_gateway()
    while _live_engines:
        _live_engines.pop().stop()
    get_engine.clear()


def _on_language_change() -> None:
    engine = current_engine()
    if engine is not None:
        engine.set_language(st.session_state["language"])


def render_control_bar():
    """Draw the top bar — Start/Stop · camera | ip | Exercise | Voice model ·
    Coach voice · Status — and return the live engine (None until it is built)."""
    cols = st.columns(
        [0.85, 0.75, 1.0, 1.35, 0.8, 1.35, 1.0, 0.95, 1.8], vertical_alignment="bottom"
    )

    with cols[2]:
        st.selectbox(
            "Camera",
            options=["webcam", "ip", "phone"],
            key="source",
            help="webcam = this laptop; ip = phone running the IP Webcam app; "
            "phone = the KlaiSen app (scan the QR on the camera panel)",
        )
    with cols[3]:
        st.text_input(
            "IP Webcam URL",
            key="ip_url",
            placeholder="http://192.168.1.42:8080/video",
            disabled=st.session_state["source"] != "ip",
        )
    with cols[4]:
        st.selectbox(
            "Rotate",
            options=[0, 90, 180, 270],
            key="ip_rotate",
            format_func=lambda d: f"{d}°",
            disabled=st.session_state["source"] != "ip",
            help="Clockwise rotation of the phone stream (portrait phone → usually 270°)",
        )
    with cols[5]:
        labels = {k: label for k, label, _ in EXERCISE_CHOICES}
        disabled = [label for _, label, enabled in EXERCISE_CHOICES if not enabled]
        st.selectbox(
            "Exercise",
            options=[k for k, _, enabled in EXERCISE_CHOICES if enabled],
            format_func=lambda k: labels[k],
            key="exercise_key",
            help="Coming soon: " + ", ".join(d.split(" (")[0] for d in disabled),
        )
    with cols[6]:
        st.selectbox("Voice model", options=["voxcpm", "gemini"], key="tts")
    engine = current_engine()
    with cols[7]:
        # The engine owns the language once it exists: the phone can change it
        # too, so the widget follows the engine (render_status() reruns the page
        # when they differ).
        if engine is not None:
            st.session_state["language"] = engine.language
        st.selectbox(
            "Coach voice",
            options=list(LANGUAGE_LABELS),
            format_func=LANGUAGE_LABELS.get,
            key="language",
            on_change=_on_language_change,
            help="Language the coach speaks and writes. Works at any time, also "
            "from the phone; the next line uses it.",
        )

    snap = engine.snapshot() if engine is not None else None
    # Start is a two-phase button: with no engine it builds one (model load);
    # with a ready engine it begins the routine. It is disabled while loading,
    # running or finished so `begin_routine()` can never fire twice.
    start_disabled = snap is not None and snap.status != "ready"

    with cols[0]:
        if st.button(
            "▶ Start",
            key="ctl_start",
            type="primary",
            width="stretch",
            disabled=start_disabled,
        ):
            if st.session_state["source"] == "ip" and not st.session_state["ip_url"]:
                st.error("An IP Webcam URL is required for the ip source.")
            else:
                if engine is None:
                    engine = get_engine(
                        os.getenv(ENGINE_ENV, "pipeline").lower(), str(_runs_dir())
                    )
                    st.session_state["engine"] = engine
                snap = engine.snapshot()
                if snap.status == "ready" and snap.routine.t0 is None:
                    engine.begin_routine()
                    # begin_routine() flips status to "running" within this same
                    # script pass, but the Start button's `disabled=` prop above
                    # was already computed from the pre-click snapshot. Rerun so
                    # the next pass renders it disabled (same reasoning as the
                    # ready/error rerun in render_status() below).
                    st.rerun()
                elif snap.status == "loading":
                    st.info("Loading models — Start re-enables when Ready.")
    with cols[1]:
        if st.button("■ Stop", key="ctl_stop", width="stretch"):
            release_engine()
            engine = None

    with cols[8]:
        render_status()

    return engine


@st.fragment(run_every=1.0)
def render_status() -> None:
    """Status pill, elapsed clock, fps, loading progress and error — polled
    every 1 s so the ~40 s model load is visible without user interaction (the
    elapsed clock only has second resolution, so a faster tick buys nothing and
    costs engine throughput — see the rerun budget in `webui/pages/home.py`).
    Everything is drawn inside this fragment (fragments must not write to
    containers outside themselves)."""
    engine = current_engine()
    snap = engine.snapshot() if engine is not None else None
    status = snap.status if snap else "idle"
    emoji, label = status_pill(status)
    elapsed = fmt_clock(snap.elapsed_s if snap else 0.0)
    fps = snap.camera.fps if snap else 0.0
    st.markdown(
        f"**Status** {emoji} {label} · `{elapsed}` · {fps:.0f} fps · "
        f"<small>{engine.session().session_id if engine else '—'}</small>",
        unsafe_allow_html=True,
    )

    if snap is not None and snap.status == "loading":
        busy = [s.name for s in snap.loading if s.status in ("pending", "loading")]
        waiting = snap.camera.source == "phone" and busy == ["camera"]
        title = "Waiting for the phone…" if waiting else "Loading models…"
        with st.status(title, expanded=not waiting):  # keep the QR in view
            for step in snap.loading:
                icon, _ = status_pill(step.status)
                st.write(f"{icon} **{step.name}** — {step.status} {step.detail}")

    if snap is not None and snap.error:
        st.error(snap.error, icon="🚨")
        failed = [s for s in snap.loading if s.status == "failed"]
        if failed:
            st.caption(
                "Failed stages: "
                + ", ".join(f"**{s.name}** ({s.detail})" for s in failed)
            )
        st.caption(
            "Rehearsal fallback: stop the app and relaunch with "
            "`WORKOUT_UI_ENGINE=fake uv run python main.py`."
        )

    # The Start button's `disabled` flag lives outside this fragment; rerun the
    # whole page when loading finishes so it re-enables, and when a disconnected
    # phone sends the engine back to waiting.
    if engine is not None and engine.language != st.session_state["language"]:
        st.rerun()  # changed from the phone; the picker lives outside this fragment
    if status != st.session_state["last_status"]:
        st.session_state["last_status"] = status
        if status in ("loading", "ready", "error"):
            st.rerun()
