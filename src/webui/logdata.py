"""Pure data shaping for the Log page — no Streamlit, so it is unit-testable.

Reads either the live engine's in-memory stream or a finished run's artifacts
from `runs/<id>/`, and normalizes both into the same rows/frames.
"""

from __future__ import annotations

import json

import pandas as pd

from engine.audio_archive import AudioArchive
from webui.format import fmt_clock

_METRIC_COLUMNS = [
    "t",
    "tilt_deg",
    "target_deg",
    "upper",
    "lower",
    "in_target",
    "set_index",
    "score",
]


def event_rows(events) -> list[dict]:
    return [
        {
            "seq": e.seq,
            "time": fmt_clock(e.elapsed_s),
            "stage": e.stage,
            "kind": e.kind,
            "message": e.message,
            "data": json.dumps(e.data, ensure_ascii=False) if e.data else "",
        }
        for e in events
    ]


def filter_rows(
    rows: list[dict], stages: list[str], kinds: list[str], query: str
) -> list[dict]:
    needle = (query or "").strip().lower()
    out = []
    for row in rows:
        if stages and row["stage"] not in stages:
            continue
        if kinds and row["kind"] not in kinds:
            continue
        if needle and needle not in f"{row['message']} {row['kind']}".lower():
            continue
        out.append(row)
    return out


def _frame_from_records(records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=_METRIC_COLUMNS)
    frame = pd.DataFrame(records)
    frame["upper"] = frame["target_deg"] + frame["tolerance_deg"]
    frame["lower"] = frame["target_deg"] - frame["tolerance_deg"]
    return frame[_METRIC_COLUMNS]


def metrics_frame(rows) -> pd.DataFrame:
    """`rows` are MetricRow dataclasses from MetricSeries.rows()."""
    return _frame_from_records(
        [
            {
                "t": r.t,
                "tilt_deg": r.tilt_deg,
                "target_deg": r.target_deg,
                "tolerance_deg": r.tolerance_deg,
                "in_target": r.in_target,
                "set_index": r.set_index,
                "score": r.score,
            }
            for r in rows
        ]
    )


def load_session(session) -> dict:
    """Read a finished run's artifacts back off disk."""
    events: list[dict] = []
    if session.events_path.exists():
        for line in session.events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            events.append(
                {
                    "seq": raw["seq"],
                    "time": fmt_clock(raw.get("elapsed_s", 0.0)),
                    "stage": raw.get("stage", ""),
                    "kind": raw.get("kind", ""),
                    "message": raw.get("message", ""),
                    "data": json.dumps(raw.get("data", {}), ensure_ascii=False)
                    if raw.get("data")
                    else "",
                }
            )

    if session.metrics_path.exists():
        raw_frame = pd.read_csv(session.metrics_path)
        metrics = _frame_from_records(raw_frame.to_dict("records"))
    else:
        metrics = pd.DataFrame(columns=_METRIC_COLUMNS)

    return {
        "events": events,
        "metrics": metrics,
        "clips": AudioArchive.load_index(session.audio_dir),
        "manifest": session.read_manifest(),
    }
