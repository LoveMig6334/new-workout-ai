from webui.format import (
    fmt_clock,
    fmt_deg,
    fmt_ms,
    phase_th,
    severity_bar,
    status_pill,
    view_label,
)


def test_fmt_clock_is_mm_ss():
    assert fmt_clock(0) == "00:00"
    assert fmt_clock(67.4) == "01:07"
    assert fmt_clock(3599) == "59:59"


def test_fmt_clock_clamps_negatives_to_zero():
    assert fmt_clock(-5) == "00:00"


def test_fmt_ms_has_one_decimal():
    assert fmt_ms(18.42) == "18.4 ms"


def test_fmt_deg_shows_sign_and_handles_nan():
    assert fmt_deg(-34.21) == "-34.2°"
    assert fmt_deg(12.0) == "+12.0°"
    assert fmt_deg(float("nan")) == "—"


def test_severity_bar_scales_with_severity():
    assert severity_bar(0.0, width=10).count("█") == 0
    assert severity_bar(0.5, width=10).count("█") == 5
    assert severity_bar(1.5, width=10).count("█") == 10
    assert len(severity_bar(0.3, width=10)) == 10


def test_phase_th_translates_known_phases_and_passes_through_unknown():
    assert phase_th("hold") == "ยืดค้าง"
    assert phase_th("countdown") == "นับถอยหลัง"
    assert phase_th("weird") == "weird"


def test_status_pill_returns_emoji_and_label():
    emoji, label = status_pill("running")
    assert emoji and label == "Running"
    assert status_pill("error")[1] == "Error"


def test_view_label_marks_bad_framing():
    assert "front" in view_label("front", True)
    assert view_label("side", False).startswith("⚠")
