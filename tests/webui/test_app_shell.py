from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "src" / "webui" / "app.py")


@pytest.fixture(autouse=True)
def fake_engine_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKOUT_UI_ENGINE", "fake")
    monkeypatch.setenv("WORKOUT_RUNS_DIR", str(tmp_path))
    # `get_engine` is an `st.cache_resource` singleton that outlives AppTest
    # instances; clear it so every test gets a fresh FakeEngine.
    from webui.runtime import get_engine

    get_engine.clear()
    yield
    get_engine.clear()


def _run():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def test_app_renders_without_exceptions():
    at = _run()
    assert not at.exception


def test_default_page_is_home():
    at = _run()
    assert at.session_state["page"] == "home"


def test_sidebar_exposes_home_and_log_buttons():
    at = _run()
    labels = [b.label for b in at.sidebar.button]
    assert any("Home" in label for label in labels)
    assert any("Log" in label for label in labels)


def test_clicking_log_switches_the_page():
    at = _run()
    log_button = next(b for b in at.sidebar.button if "Log" in b.label)
    log_button.click().run()
    assert at.session_state["page"] == "log"


def test_minimize_button_collapses_the_nav():
    at = _run()
    assert at.session_state["nav_collapsed"] is False
    collapse = next(b for b in at.sidebar.button if b.key == "nav_collapse")
    collapse.click().run()
    assert at.session_state["nav_collapsed"] is True


def test_collapsed_nav_offers_a_restore_button():
    at = _run()
    next(b for b in at.sidebar.button if b.key == "nav_collapse").click().run()
    assert any(b.key == "nav_expand" for b in at.button)


def test_control_bar_start_button_begins_the_routine():
    at = _run()
    start = next(b for b in at.button if b.key == "ctl_start")
    start.click().run()
    assert not at.exception
    engine = at.session_state["engine"]
    assert engine.snapshot().routine.t0 is not None


def test_switching_to_log_after_start_renders_without_exceptions():
    """The Log page's live-view body (`_render_live` / `_render_downloads`)
    only ever executes once an engine exists; a page-switch test that never
    starts a routine (like test_clicking_log_switches_the_page) can't catch a
    panel raising inside that branch."""
    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    log_button = next(b for b in at.sidebar.button if "Log" in b.label)
    log_button.click().run()
    assert not at.exception
    assert at.session_state["page"] == "log"


def test_log_accumulator_resets_when_the_engine_changes():
    """Regression test for the Log page showing the PREVIOUS run's events
    after Stop -> Start: `log_seq`/`log_events` used to be reset only by
    `init_state()`'s `setdefault`, which is a no-op after the first run, so a
    second engine's events were appended on top of (or masked behind, if the
    old `log_seq` was already past the new engine's event count) the first
    engine's stale rows. `_render_live` now resets both whenever the engine
    identity changes."""
    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    next(b for b in at.sidebar.button if "Log" in b.label).click().run()
    assert not at.exception

    engine1 = at.session_state["log_engine"]
    events_after_run1 = at.session_state["log_events"]
    assert engine1 is at.session_state["engine"]
    assert len(events_after_run1) > 0

    next(b for b in at.button if b.key == "ctl_stop").click().run()
    assert not at.exception  # exercises the recorded-session branch too

    next(b for b in at.button if b.key == "ctl_start").click().run()
    assert not at.exception
    engine2 = at.session_state["engine"]
    assert engine2 is not engine1  # Stop -> Start built a genuinely new engine

    # The accumulator must have followed the new engine: a fresh list object
    # (not the first engine's rows, mutated or left untouched), tracking
    # engine2, containing exactly engine2's own events.
    events_after_run2 = at.session_state["log_events"]
    assert events_after_run2 is not events_after_run1
    assert at.session_state["log_engine"] is engine2
    assert at.session_state["log_seq"] == engine2.events_since(0)[-1].seq
    assert len(events_after_run2) == len(engine2.events_since(0))


def test_start_is_disabled_and_inert_once_the_routine_is_running():
    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    engine = at.session_state["engine"]
    start = next(b for b in at.button if b.key == "ctl_start")
    assert start.proto.disabled is True
    # AppTest does not enforce `disabled`, so a second click exercises the guard.
    start.click().run()
    starts = [e for e in engine.events_since(0) if e.kind == "session_start"]
    assert len(starts) == 1


def test_page_is_branded_klaisen():
    from webui.nav import APP_NAME, APP_TAGLINE

    assert APP_NAME == "KlaiSen V2.1"
    assert APP_TAGLINE == "Demo WebUI"
    at = _run()
    assert any(APP_NAME in m.value for m in at.sidebar.markdown)


def test_layout_settings_have_defaults_and_are_adjustable():
    at = _run()
    assert at.session_state["panel_h"] > 0
    assert at.session_state["timeline_h"] > 0
    assert at.session_state["show_timeline"] is True
    slider = next(s for s in at.sidebar.slider if s.key == "timeline_h")
    slider.set_value(200).run()
    assert not at.exception
    assert at.session_state["timeline_h"] == 200


def test_video_panels_scale_independently_of_the_chart_panels():
    from webui.pages.home import grid

    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    assert at.session_state["video_h"] > 0 and at.session_state["video_w"] > 0
    next(s for s in at.sidebar.slider if s.key == "video_h").set_value(400).run()
    next(s for s in at.sidebar.slider if s.key == "video_w").set_value(2.5).run()
    assert not at.exception
    assert at.session_state["video_h"] == 400
    assert at.session_state["panel_h"] != 400  # chart panels untouched
    assert grid(2.5) == [2.5, 1.5, 0.9]
    # The CSS cap follows the video slider, not the chart one.
    css = " ".join(m.value for m in at.markdown if "stImage" in m.value)
    assert "max-height: 400px" in css


def test_home_has_the_five_steps_and_the_timeline_after_start():
    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    text = " ".join(m.value for m in at.markdown)
    for title in (
        "1 · Camera input",
        "2 · Pose estimation",
        "3 · 2D skeleton",
        "4 · Angle measurement",
        "5 · Local LLM",
        "Voice (TTS)",
        "Routine timeline",
    ):
        assert title in text, title


def test_timeline_can_be_hidden_from_settings():
    at = _run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    next(c for c in at.sidebar.checkbox if c.key == "show_timeline").uncheck().run()
    assert not at.exception
    assert "Routine timeline" not in " ".join(m.value for m in at.markdown)


def test_timeline_play_starts_the_routine_then_toggles_pause(tmp_path):
    at = _run()
    # With the FakeEngine a single ▶ Start click both builds the engine and
    # begins the routine (it is Ready immediately), so hand the page a ready,
    # not-yet-started engine directly to exercise the timeline's own ▶ Play.
    from engine.fake import FakeEngine

    engine = FakeEngine(runs_dir=tmp_path)
    engine.start()
    at.session_state["engine"] = engine
    at.run()
    assert engine.snapshot().routine.t0 is None
    play = next(b for b in at.button if b.key == "tl_play")
    assert play.label.startswith("▶ Play")
    play.click().run()
    assert not at.exception
    assert engine.snapshot().routine.t0 is not None

    pause = next(b for b in at.button if b.key == "tl_play")
    assert pause.label == "⏸ Pause"
    pause.click().run()
    assert engine.snapshot().routine.paused is True
    resume = next(b for b in at.button if b.key == "tl_play")
    assert resume.label == "▶ Resume"
    resume.click().run()
    assert engine.snapshot().routine.paused is False


def test_control_bar_has_a_rotate_picker_that_only_applies_to_the_ip_source():

    at = _run()
    rotate = next(sb for sb in at.selectbox if sb.key == "ip_rotate")
    assert rotate.value == 270  # portrait phone default
    assert rotate.proto.disabled is True  # webcam source -> inert
    # The webcam never rotates, whatever the picker says.
    at.session_state["source"] = "webcam"
    at.run()
    assert at.session_state["ip_rotate"] == 270


def _language_picker(at):
    return next(sb for sb in at.selectbox if sb.key == "language")


def test_coach_language_picker_drives_the_engine_and_follows_the_phone():
    at = _run()
    assert _language_picker(at).value == "th"
    _language_picker(at).set_value("en").run()  # before Start: used to build it
    next(b for b in at.button if b.key == "ctl_start").click().run()
    engine = at.session_state["engine"]
    assert engine.language == "en"
    _language_picker(at).set_value("th").run()  # live switch
    assert engine.language == "th"
    engine.set_language("en")  # what the gateway does when the phone asks
    at.run()
    assert _language_picker(at).value == "en" and engine.language == "en"
    assert not at.exception
