"""Immutable state published by PipelineEngine, one sub-snapshot per UI stage.

The UI thread only ever reads these objects; it must never touch pipeline
internals. Frames cross this boundary as pre-encoded JPEG bytes so the UI never
imports OpenCV.
"""

from __future__ import annotations

import csv
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

from analysis.types import RuleViolation

if TYPE_CHECKING:  # pragma: no cover - typing only
    from engine.audio_archive import AudioClip


@dataclass(frozen=True)
class LoadStep:
    name: str
    status: str = "pending"  # pending | loading | ok | skipped | failed
    detail: str = ""


@dataclass(frozen=True)
class CameraStage:
    source: str = "webcam"
    url: Optional[str] = None
    connected: bool = False
    frame_w: int = 0
    frame_h: int = 0
    fps: float = 0.0
    frame_seq: int = 0
    jpeg: Optional[bytes] = None
    # source="phone" only (from StreamCapture.status()): the connected device,
    # the Wi-Fi / USB pair URLs the dashboard renders as a QR, and link stats
    # (uplink_fps, kbps, rtt_ms, overwritten, last_frame_age_s).
    client: Optional[str] = None
    pair_url: Optional[str] = None
    usb_pair_url: Optional[str] = None
    link: dict = field(default_factory=dict)


# eq=False: the ndarray fields would make the generated __eq__/__hash__ raise
# ("truth value of an array is ambiguous"); identity comparison is all we need.
@dataclass(frozen=True, eq=False)
class PoseStage:
    ok: bool = False
    keypoints: Optional[np.ndarray] = None  # (17, 2) COCO-17, frame pixels
    scores: Optional[np.ndarray] = None  # (17,)
    mean_score: float = 0.0
    view: str = "unknown"
    view_ok: bool = False
    infer_ms: float = 0.0
    overlay_jpeg: Optional[bytes] = None
    rig_3d: Optional[np.ndarray] = None  # (17, 3) H36M-17, visualization only
    rig_conf: Optional[np.ndarray] = None  # (17,)
    lift_ms: float = 0.0


@dataclass(frozen=True)
class ScoringStage:
    exercise_name: Optional[str] = None
    exercise_th: str = ""
    side: Optional[str] = None
    measured_deg: float = float("nan")  # baseline-relative: what the rules score
    raw_tilt_deg: float = float("nan")  # as detected in the frame, before baseline
    target_deg: Optional[float] = None
    tolerance_deg: Optional[float] = None
    dead_zone_deg: Optional[float] = None  # smoothstep curve: x1.0 up to here
    max_error_deg: Optional[float] = None  # smoothstep curve: x0.0 from here
    baseline_tilt_deg: Optional[float] = None
    in_target: bool = False
    violations: tuple[RuleViolation, ...] = ()
    set_index: int = 0
    in_target_ms: int = 0
    drift_count: int = 0
    live_score: int = 0  # 100 x mean smoothstep multiplier so far this set
    live_multiplier: float = float("nan")  # this frame's multiplier (NaN = unscored)
    set_scores: tuple[int, ...] = ()


@dataclass(frozen=True)
class LLMStage:
    model: str = "Qwen3.5-9B · local-mtp :8001"
    submits: int = 0
    results: int = 0
    busy: bool = False
    last_kind: Optional[str] = None  # "live" | "summary"
    last_prompt: str = ""
    last_text: str = ""
    last_latency_ms: float = 0.0


@dataclass(frozen=True)
class VoiceStage:
    engine: str = "voxcpm"
    speaking: bool = False
    language: str = "th"  # what the coach speaks: "th" | "en"
    last_clip: Optional["AudioClip"] = None
    clips: tuple = ()


@dataclass(frozen=True)
class RoutineStage:
    phase: str = "setup"
    set_index: int = 0
    sets_total: int = 4
    side: Optional[str] = None
    next_side: Optional[str] = None
    position_progress: float = 0.0
    countdown_value: int = 3
    hold_elapsed_s: float = 0.0
    hold_remaining_s: float = 0.0
    t0: Optional[float] = None  # monotonic ts of the first countdown
    summary_text: str = ""
    paused: bool = False  # routine clock frozen by engine.pause()


# eq=False for the same reason as PoseStage (it embeds one).
@dataclass(frozen=True, eq=False)
class EngineSnapshot:
    status: str = "idle"  # idle|loading|ready|running|finished|error
    loading: tuple[LoadStep, ...] = ()
    error: Optional[str] = None
    elapsed_s: float = 0.0
    camera: CameraStage = field(default_factory=CameraStage)
    pose: PoseStage = field(default_factory=PoseStage)
    scoring: ScoringStage = field(default_factory=ScoringStage)
    llm: LLMStage = field(default_factory=LLMStage)
    voice: VoiceStage = field(default_factory=VoiceStage)
    routine: RoutineStage = field(default_factory=RoutineStage)
    last_event_seq: int = 0
    seq: int = 0

    @staticmethod
    def empty() -> "EngineSnapshot":
        return EngineSnapshot()


@dataclass(frozen=True)
class MetricRow:
    t: float
    tilt_deg: float
    target_deg: float
    tolerance_deg: float
    in_target: bool
    set_index: int
    score: int


class MetricSeries:
    """Bounded ring buffer of per-frame scoring metrics, for the Log page chart
    and the metrics.csv artifact."""

    def __init__(self, maxlen: int = 4000):
        self._lock = threading.Lock()
        self._rows: deque[MetricRow] = deque(maxlen=maxlen)

    def append(
        self,
        t: float,
        tilt_deg: float,
        target_deg: float,
        tolerance_deg: float,
        in_target: bool,
        set_index: int,
        score: int,
    ) -> None:
        """Record one frame. Callers pass floats — use ``float("nan")`` for an
        unknown tilt/target/tolerance, never ``None`` — so ``to_csv`` stays
        well-defined (NaN serializes as ``nan``; None would not round-trip)."""
        with self._lock:
            self._rows.append(
                MetricRow(
                    t=t,
                    tilt_deg=tilt_deg,
                    target_deg=target_deg,
                    tolerance_deg=tolerance_deg,
                    in_target=in_target,
                    set_index=set_index,
                    score=score,
                )
            )

    def rows(self) -> list[MetricRow]:
        with self._lock:
            return list(self._rows)

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)

    def to_csv(self, path: Path) -> None:
        rows = self.rows()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "t",
                    "tilt_deg",
                    "target_deg",
                    "tolerance_deg",
                    "in_target",
                    "set_index",
                    "score",
                ]
            )
            for r in rows:
                writer.writerow(
                    [
                        r.t,
                        r.tilt_deg,
                        r.target_deg,
                        r.tolerance_deg,
                        r.in_target,
                        r.set_index,
                        r.score,
                    ]
                )
