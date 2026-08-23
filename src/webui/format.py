"""Pure display formatters. No Streamlit import — so they stay unit-testable."""

from __future__ import annotations

import math

_PHASE_TH = {
    "setup": "เริ่มต้น",
    "positioning": "จัดท่า",
    "countdown": "นับถอยหลัง",
    "hold": "ยืดค้าง",
    "transition": "เปลี่ยนข้าง",
    "summary": "สรุปผล",
    "done": "จบ",
}

_STATUS_PILL = {
    "idle": ("⚪", "Idle"),
    "loading": ("🟡", "Loading"),
    "ready": ("🔵", "Ready"),
    "running": ("🟢", "Running"),
    "finished": ("✅", "Finished"),
    "error": ("🔴", "Error"),
    "ok": ("🟢", "OK"),
    "warn": ("🟠", "Warn"),
    "active": ("🟢", "Active"),
    "failed": ("🔴", "Failed"),
    "skipped": ("⚪", "Skipped"),
    "pending": ("⚪", "Pending"),
}


def fmt_clock(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_ms(ms: float) -> str:
    return f"{ms:.1f} ms"


def fmt_deg(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.1f}°"


def severity_bar(severity: float, width: int = 10) -> str:
    filled = int(round(max(0.0, min(1.0, severity)) * width))
    return "█" * filled + "░" * (width - filled)


def phase_th(phase: str) -> str:
    return _PHASE_TH.get(phase, phase)


def status_pill(status: str) -> tuple[str, str]:
    return _STATUS_PILL.get(status, ("⚪", status.title()))


def view_label(view: str, ok: bool) -> str:
    return f"👁 {view}" if ok else f"⚠ {view} (rotate to face the camera)"
