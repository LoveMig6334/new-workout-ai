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
    engine = at.session_state["engine"]
    assert engine.snapshot().routine.t0 is not None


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
