"""The dashboard side of source="phone": control-bar option, pairing view on
the camera panel, and the gateway attached to / detached from the engine."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "src" / "webui" / "app.py")


@pytest.fixture(autouse=True)
def fake_engine_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKOUT_UI_ENGINE", "fake")
    monkeypatch.setenv("WORKOUT_RUNS_DIR", str(tmp_path))
    from webui import runtime

    calls = []
    # Never bind a real port from AppTest: record the attach instead.
    monkeypatch.setattr(
        runtime,
        "attach_phone_gateway",
        lambda engine, port: calls.append((engine, port)),
    )
    runtime.get_engine.clear()
    yield calls
    runtime.get_engine.clear()


def test_camera_picker_offers_the_phone_and_disables_ip_inputs():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    source = next(sb for sb in at.selectbox if sb.key == "source")
    assert "phone" in source.options
    source.set_value("phone").run()
    assert next(t for t in at.text_input if t.key == "ip_url").proto.disabled
    assert next(sb for sb in at.selectbox if sb.key == "ip_rotate").proto.disabled


def test_start_with_phone_shows_pairing_and_attaches_the_gateway(fake_engine_env):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    next(sb for sb in at.selectbox if sb.key == "source").set_value("phone").run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    assert not at.exception
    engine = at.session_state["engine"]
    assert engine.config.source == "phone"
    assert fake_engine_env == [(engine, 8765)]  # gateway pointed at this engine
    snap = engine.snapshot()
    assert snap.camera.pair_url  # fake engine is still "waiting for the phone"
    codes = [c.value for c in at.code]
    assert snap.camera.pair_url in codes  # pairing view rendered the URL


def test_webcam_start_does_not_touch_the_gateway(fake_engine_env):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    next(b for b in at.button if b.key == "ctl_start").click().run()
    assert not at.exception and fake_engine_env == []


def test_attach_and_detach_against_a_real_gateway(monkeypatch):
    from engine.fake import FakeEngine
    from mobile import gateway as gateway_mod
    from webui import runtime

    monkeypatch.undo()  # this test wants the real attach_phone_gateway
    monkeypatch.setattr(gateway_mod, "_GATEWAY", None)
    try:
        engine = FakeEngine()
        assert runtime.attach_phone_gateway(engine, 0) is True
        gw = gateway_mod.current_gateway()
        assert gw is not None and gw.attached
        assert engine.audio_sink == gw.send_audio  # coach voice can go to the phone
        runtime.detach_phone_gateway()
        assert not gw.attached and gw.running  # socket (and phone) stay up
    finally:
        gateway_mod.shutdown_gateway()
    runtime.detach_phone_gateway()  # no gateway: a no-op, never creates one
    assert gateway_mod.current_gateway() is None
