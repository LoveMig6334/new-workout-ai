import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from demo_check import format_rows, preflight  # noqa: E402


def test_preflight_returns_named_checks():
    names = [name for name, _, _ in preflight()]
    assert "python packages" in names
    assert "pose weights" in names
    assert "llm endpoint" in names
    assert "tts weights" in names
    assert "coach voice" in names
    assert "ffmpeg" in names


def test_every_row_has_a_hint_when_it_fails():
    for name, ok, hint in preflight():
        if not ok:
            assert hint, f"failing check {name} must carry a hint"


def test_format_rows_marks_pass_and_fail():
    out = format_rows([("a", True, ""), ("b", False, "do the thing")])
    assert "✅" in out and "❌" in out
    assert "do the thing" in out
