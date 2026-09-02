from engine.fake import FakeEngine
from webui.components.timeline import next_line, on_play_pause, play_button_label


def test_play_label_follows_engine_state():
    assert play_button_label("loading", None, False).startswith("▶ Play")
    assert play_button_label("ready", None, False) == "▶ Play"
    assert play_button_label("running", 10.0, False) == "⏸ Pause"
    assert play_button_label("running", 10.0, True) == "▶ Resume"


def test_on_play_pause_starts_then_toggles(tmp_path):
    engine = FakeEngine(runs_dir=tmp_path)
    engine.start()
    on_play_pause(engine, engine.snapshot())
    assert engine.snapshot().routine.t0 is not None
    on_play_pause(engine, engine.snapshot())
    assert engine.snapshot().routine.paused is True
    on_play_pause(engine, engine.snapshot())
    assert engine.snapshot().routine.paused is False


def test_on_play_pause_is_inert_while_loading(tmp_path):
    engine = FakeEngine(runs_dir=tmp_path)  # status "idle" until start()
    on_play_pause(engine, engine.snapshot())
    assert engine.snapshot().routine.t0 is None


def test_next_line_reports_end_of_routine():
    assert "จบรายการแล้ว" in next_line([])
