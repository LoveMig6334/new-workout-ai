"""The routine timeline — what *will* happen during one exercise, and what
actually did.

`plan_timeline` is derived purely from RoutineConfig, so the UI can draw the
whole 2-minute strip the moment the user presses Start. `merge_timeline` folds
the live event stream onto it: each planned segment gets a status and any
dynamic events (spoken cues, coaching, drift, bad framing) that landed inside it.

t = 0 is the countdown of set 0. Positioning has no fixed length (it ends when
the user holds still), so the UI renders it as a separate pre-step chip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from engine.events import EventKind
from routine import RoutineConfig

_SIDE_TH = {"left": "ซ้าย", "right": "ขวา"}

# Event kinds that get pinned onto the strip as markers.
MARKER_KINDS = frozenset(
    {
        EventKind.TTS_CUE.value,
        EventKind.TTS_SPEAK.value,
        EventKind.LLM_RESULT.value,
        EventKind.DRIFT.value,
        EventKind.VIEW_INVALID.value,
        EventKind.SET_COMPLETE.value,
    }
)


@dataclass(frozen=True)
class TimelineEntry:
    key: str
    kind: str  # countdown | hold | transition | summary
    label_th: str
    label_en: str
    stage: str
    offset_s: float
    duration_s: float
    set_index: int | None = None
    side: str | None = None


@dataclass(frozen=True)
class TimelineMarker:
    offset_s: float  # from t0
    kind: str
    stage: str
    label: str


@dataclass(frozen=True)
class TimelineRow:
    entry: TimelineEntry
    status: str  # pending | active | done
    progress: float  # 0..1, meaningful when status == "active"
    markers: tuple[TimelineMarker, ...] = ()


def plan_timeline(config: RoutineConfig) -> tuple[TimelineEntry, ...]:
    entries: list[TimelineEntry] = []
    offset = 0.0
    last = config.sets - 1
    for i, side in enumerate(config.order):
        side_th = _SIDE_TH.get(side, side)
        entries.append(
            TimelineEntry(
                key=f"set{i}_countdown",
                kind="countdown",
                label_th=f"นับถอยหลัง · {side_th}",
                label_en=f"Countdown {i + 1}",
                stage="routine",
                offset_s=offset,
                duration_s=float(config.countdown_s),
                set_index=i,
                side=side,
            )
        )
        offset += float(config.countdown_s)
        entries.append(
            TimelineEntry(
                key=f"set{i}_hold",
                kind="hold",
                label_th=f"ยืดค้าง {int(config.hold_s)} วิ · {side_th}",
                label_en=f"Hold {i + 1} ({side})",
                stage="scoring",
                offset_s=offset,
                duration_s=float(config.hold_s),
                set_index=i,
                side=side,
            )
        )
        offset += float(config.hold_s)
        if i != last:
            entries.append(
                TimelineEntry(
                    key=f"set{i}_transition",
                    kind="transition",
                    label_th="เปลี่ยนข้าง",
                    label_en="Switch sides",
                    stage="voice",
                    offset_s=offset,
                    duration_s=float(config.transition_s),
                    set_index=i,
                    side=config.order[i + 1],
                )
            )
            offset += float(config.transition_s)
    entries.append(
        TimelineEntry(
            key="summary",
            kind="summary",
            label_th="สรุปผล",
            label_en="Summary",
            stage="llm",
            offset_s=offset,
            duration_s=float(config.summary_s),
        )
    )
    return tuple(entries)


def timeline_duration_s(entries: Sequence[TimelineEntry]) -> float:
    if not entries:
        return 0.0
    last = entries[-1]
    return last.offset_s + last.duration_s


def merge_timeline(
    entries: Sequence[TimelineEntry],
    events: Iterable,
    t0: float,
    now: float,
) -> tuple[TimelineRow, ...]:
    """Fold the live event stream onto the planned strip.

    `t0` is the monotonic timestamp of the first countdown; `now` is the current
    monotonic time. Events carry absolute `ts`, so marker offsets are `ts - t0`.
    """
    elapsed = now - t0
    marks = [
        TimelineMarker(
            offset_s=ev.ts - t0,
            kind=ev.kind,
            stage=ev.stage,
            label=ev.message,
        )
        for ev in events
        if ev.kind in MARKER_KINDS
    ]

    rows: list[TimelineRow] = []
    for e in entries:
        start, end = e.offset_s, e.offset_s + e.duration_s
        if elapsed >= end:
            status, progress = "done", 1.0
        elif elapsed >= start:
            status = "active"
            progress = (elapsed - start) / e.duration_s if e.duration_s > 0 else 1.0
        else:
            status, progress = "pending", 0.0
        own = tuple(m for m in marks if start <= m.offset_s < end)
        rows.append(
            TimelineRow(
                entry=e,
                status=status,
                progress=max(0.0, min(1.0, progress)),
                markers=own,
            )
        )
    return tuple(rows)
