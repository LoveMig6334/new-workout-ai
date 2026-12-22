"""Append-only, sequence-numbered event stream for the pipeline.

Every meaningful thing that happens during a session becomes a PipelineEvent:
phase changes, countdown ticks, LLM submissions, spoken clips, drifts. The UI
polls with `since(seq)` and renders them on the timeline and the Log page; the
JSONL sink makes a run reviewable after the demo.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

# Which UI stage card an event belongs to. The Home page highlights the card
# whose stage just fired, so the audience can follow the data flow.
STAGE_CAMERA = "camera"
STAGE_POSE = "pose"
STAGE_SCORING = "scoring"
STAGE_LLM = "llm"
STAGE_VOICE = "voice"
STAGE_ROUTINE = "routine"
STAGE_SYSTEM = "system"


class EventKind(str, Enum):
    SESSION_START = "session_start"
    MODEL_LOADED = "model_loaded"
    CAMERA_CONNECTED = "camera_connected"
    CAMERA_LOST = "camera_lost"
    PHASE_CHANGE = "phase_change"
    POSITION_OK = "position_ok"
    CALIBRATED = "calibrated"
    CALIBRATION_FAILED = "calibration_failed"
    COUNTDOWN = "countdown"
    SET_STARTED = "set_started"
    SET_COMPLETE = "set_complete"
    SWITCH_SIDES = "switch_sides"
    ROUTINE_COMPLETE = "routine_complete"
    DRIFT = "drift"
    VIEW_INVALID = "view_invalid"
    VIEW_OK = "view_ok"
    LLM_SUBMIT = "llm_submit"
    LLM_RESULT = "llm_result"
    TTS_CUE = "tts_cue"
    TTS_SPEAK = "tts_speak"
    AUDIO_SAVED = "audio_saved"
    LANGUAGE_CHANGED = "language_changed"
    ERROR = "error"


@dataclass(frozen=True)
class PipelineEvent:
    seq: int
    ts: float
    elapsed_s: float
    kind: str
    stage: str
    message: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "elapsed_s": round(self.elapsed_s, 3),
            "kind": self.kind,
            "stage": self.stage,
            "message": self.message,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class EventLog:
    """Thread-safe bounded event stream with an optional JSONL sink.

    `maxlen` bounds only what is kept in memory for the UI; the JSONL sink (when
    a `path` is given) receives every event, so nothing is lost from the record.
    """

    def __init__(
        self,
        maxlen: int = 5000,
        path: Optional[Path] = None,
        origin: Optional[float] = None,
    ):
        self._lock = threading.Lock()
        # Separate lock for the JSONL sink: three threads append (pipeline,
        # LLMWorker, TTSWorker on_clip) and `open("a")` + write is not atomic
        # across them. Keeping disk I/O off `_lock` keeps `since()` snappy.
        self._io_lock = threading.Lock()
        self._events: deque[PipelineEvent] = deque(maxlen=maxlen)
        self._seq = 0
        self._origin = origin
        self._path = Path(path) if path else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.touch()

    def set_origin(self, ts: float) -> None:
        """Set t=0 for `elapsed_s`. Called when the routine actually starts."""
        with self._lock:
            self._origin = ts

    def start_session(self, path: Optional[Path] = None) -> None:
        """Begin an empty log for a new session, written to `path`. `seq` keeps
        counting, so a reader polling `since(seq)` misses nothing."""
        with self._lock:
            self._events.clear()
            self._origin = None
            self._path = Path(path) if path else None

    def append(
        self,
        kind: EventKind | str,
        stage: str,
        message: str = "",
        data: Optional[dict] = None,
        ts: Optional[float] = None,
    ) -> PipelineEvent:
        with self._lock:
            self._seq += 1
            stamp = time.monotonic() if ts is None else ts
            if self._origin is None:
                self._origin = stamp
            ev = PipelineEvent(
                seq=self._seq,
                ts=stamp,
                elapsed_s=stamp - self._origin,
                kind=kind.value if isinstance(kind, EventKind) else str(kind),
                stage=stage,
                message=message,
                data=dict(data or {}),
            )
            self._events.append(ev)
            path = self._path
        if path is not None:
            # Outside `_lock` so a slow disk never stalls `since()`/`append()`
            # callers, but under `_io_lock` because several threads append
            # concurrently. Lines may land slightly out of seq order across
            # threads; readers sort by `seq`.
            with self._io_lock:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(ev.to_json() + "\n")
        return ev

    def since(self, seq: int) -> list[PipelineEvent]:
        with self._lock:
            return [e for e in self._events if e.seq > seq]

    def all(self) -> list[PipelineEvent]:
        with self._lock:
            return list(self._events)

    def last_seq(self) -> int:
        with self._lock:
            return self._seq
