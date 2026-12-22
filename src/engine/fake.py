"""A models-free EngineHandle.

Two jobs: (1) every UI test drives the dashboard through this instead of loading
6 GB of weights, and (2) `WORKOUT_UI_ENGINE=fake` lets the presenter rehearse the
whole dashboard with no camera and no Apple Silicon.

State advances lazily: `snapshot()` computes everything from `clock()`, so tests
control time by advancing an injected clock instead of sleeping.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from analysis.types import RuleViolation
from engine.encode import to_jpeg
from engine.engine import CUES, EngineConfig, set_result_text
from feedback.languages import check_language
from engine.events import (
    STAGE_LLM,
    STAGE_ROUTINE,
    STAGE_SCORING,
    STAGE_VOICE,
    EventKind,
    EventLog,
)
from engine.overlay import draw_pose_overlay, h36m_joint_confidences
from engine.session import SessionPaths
from engine.state import (
    CameraStage,
    EngineSnapshot,
    LLMStage,
    LoadStep,
    MetricSeries,
    PoseStage,
    RoutineStage,
    ScoringStage,
    VoiceStage,
)
from engine.timeline import plan_timeline

_LOAD_NAMES = ("camera", "pose2d", "pose3d", "llm", "tts")
_FAKE_COACHING = {
    "th": (
        "เอียงศีรษะไปทางซ้ายอีกนิดนะคะ",
        "ดีมากค่ะ ค้างไว้แบบนี้นะคะ",
        "ผ่อนไหล่สบาย ๆ ไม่ต้องเกร็งนะคะ",
    ),
    "en": (
        "Tilt your head a little more to the left.",
        "Great, hold it just like that.",
        "Relax your shoulders.",
    ),
}
_FAKE_SUMMARY = {
    "th": "วันนี้ทำได้ดีมากค่ะ ครั้งหน้าเอียงศีรษะไปทางซ้ายอีกนิดนะคะ",
    "en": "Great work today. Next time, tilt your head a little more to the left.",
}
_FAKE_HINT = {"th": "เอียงศีรษะเพิ่มอีกนิด", "en": "Tilt your head a little more"}


def _synthetic_pose(tilt_deg: float, w: int = 640, h: int = 480):
    """A believable front-view COCO-17 pose with the head tilted by `tilt_deg`."""
    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros((17,), dtype=np.float32)
    cx, sy = w / 2.0, h * 0.55
    half = w * 0.12
    kps[5] = (cx - half, sy)  # l_shoulder
    kps[6] = (cx + half, sy)  # r_shoulder
    neck_len = h * 0.22
    rad = math.radians(tilt_deg)
    kps[0] = (cx + neck_len * math.sin(rad), sy - neck_len * math.cos(rad))  # nose
    kps[3] = (kps[0][0] - w * 0.05, kps[0][1] + h * 0.02)  # l_ear
    kps[4] = (kps[0][0] + w * 0.05, kps[0][1] + h * 0.02)  # r_ear
    kps[11] = (cx - half * 0.8, sy + h * 0.28)  # l_hip
    kps[12] = (cx + half * 0.8, sy + h * 0.28)  # r_hip
    for i in (0, 3, 4, 5, 6, 11, 12):
        scores[i] = 0.92
    return kps, scores


def _synthetic_frame(t: float, w: int = 640, h: int = 480) -> np.ndarray:
    """A dark gradient with a slow horizontal sweep, so the panel visibly moves."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = 30
    frame[:, :, 1] = 34
    frame[:, :, 2] = 40
    x = int((math.sin(t * 0.6) * 0.5 + 0.5) * (w - 40))
    frame[:, x : x + 40] = (60, 66, 78)
    return frame


class FakeEngine:
    """Implements EngineHandle without touching a model, camera, or speaker."""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        clock: Callable[[], float] = time.monotonic,
        runs_dir: Optional[Path | str] = None,
        phone_connect_after_s: float = 3.0,
    ):
        self.config = config or EngineConfig()
        self._clock = clock
        # source="phone": show the pairing QR for this long, then a fake phone
        # "connects" — lets the dashboard's pairing flow be rehearsed.
        self._phone_connect_after_s = phone_connect_after_s
        self._started_at: Optional[float] = None
        # Explicit runs_dir > config.runs_dir if the caller set one > a temp dir.
        # We never default to the repo's ./runs so a `WORKOUT_UI_ENGINE=fake`
        # rehearsal leaves no `runs/fake-session/` behind. Created in start().
        if runs_dir is not None:
            self._runs_dir: Optional[Path] = Path(runs_dir)
        elif config is not None:
            self._runs_dir = Path(self.config.runs_dir)
        else:
            self._runs_dir = None
        self._session: Optional[SessionPaths] = None
        self._events = EventLog(path=None)
        self._metrics = MetricSeries()
        self._timeline = plan_timeline(self.config.routine)
        self._status = "idle"
        self._t0: Optional[float] = None
        self._paused_at: Optional[float] = None
        self._seq = 0
        self._seen_keys: set[str] = set()
        self._last_metric_t = -1.0
        self.audio_sink = None
        self.language = self.config.language

    # -- EngineHandle -----------------------------------------------------

    def start(self) -> None:
        self._ensure_session()
        self._started_at = self._clock()
        self._status = "ready"

    def _phone_waiting(self) -> bool:
        if self.config.source != "phone" or self._started_at is None:
            return False
        return self._clock() - self._started_at < self._phone_connect_after_s

    def _camera_link(self) -> dict:
        """Pairing + link fields of CameraStage for source="phone"."""
        if self.config.source != "phone":
            return {"source": "fake"}
        token = "f" * 32
        waiting = self._phone_waiting()
        return {
            "source": "phone",
            "client": None if waiting else "Pixel 8 (fake)",
            "pair_url": f"ws://192.168.0.10:{self.config.stream_port}/v1/stream?token={token}",
            "usb_pair_url": f"ws://127.0.0.1:{self.config.stream_port}/v1/stream?token={token}",
            "link": {}
            if waiting
            else {
                "uplink_fps": 30.0,
                "kbps": 2600.0,
                "rtt_ms": 9.0,
                "overwritten": 0,
                "last_frame_age_s": 0.02,
            },
        }

    def begin_routine(self) -> None:
        self._t0 = self._clock()
        self._status = "running"
        self._events.set_origin(self._t0)
        self._events.append(
            EventKind.SESSION_START, STAGE_ROUTINE, "routine started", ts=self._t0
        )
        self._events.append(
            EventKind.POSITION_OK, STAGE_ROUTINE, "ตำแหน่งพร้อม", ts=self._t0
        )

    def pause(self) -> None:
        if self._paused_at is None:
            self._paused_at = self._clock()

    def resume(self) -> None:
        # Shift t0 forward by the paused span so the synthetic routine picks up
        # exactly where it stopped, mirroring the engine's routine clock.
        if self._paused_at is not None:
            if self._t0 is not None:
                self._t0 += self._clock() - self._paused_at
            self._paused_at = None

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    def set_language(self, code: str) -> None:
        self.language = check_language(code)

    def set_audio_sink(self, sink) -> None:
        """Same surface as PipelineEngine; the fake never speaks."""
        self.audio_sink = sink

    def stop(self) -> None:
        self._status = "finished"

    def events_since(self, seq: int):
        return self._events.since(seq)

    def metrics(self) -> MetricSeries:
        return self._metrics

    def session(self) -> SessionPaths:
        return self._ensure_session()

    def _ensure_session(self) -> SessionPaths:
        if self._session is None:
            base = self._runs_dir or Path(tempfile.mkdtemp(prefix="fake-session-"))
            self._session = SessionPaths.create(base, session_id="fake-session")
        return self._session

    def timeline(self):
        return self._timeline

    def clips(self):
        return ()

    def snapshot(self) -> EngineSnapshot:
        now = self._paused_at if self._paused_at is not None else self._clock()
        self._seq += 1
        phase, side, set_index, prog, remaining, countdown = self._phase_at(now)
        self._emit_events(now, phase, set_index, side)

        tilt, target, tol = self._tilt(now, side)
        in_target = abs(tilt - target) <= tol if side else False
        kps, scores = _synthetic_pose(tilt)
        frame = _synthetic_frame(now)

        elapsed = (now - self._t0) if self._t0 is not None else 0.0
        if phase == "hold" and elapsed - self._last_metric_t >= 0.25:
            self._metrics.append(
                elapsed, tilt, target, tol, in_target, set_index, self._score(set_index)
            )
            self._last_metric_t = elapsed

        set_scores = tuple(
            self._score(i) for i in range(self._sets_completed(now, phase, set_index))
        )
        violations = (
            ()
            if in_target or side is None
            else (RuleViolation("head_lateral_tilt", 0.45, _FAKE_HINT[self.language]),)
        )

        waiting = self._phone_waiting()
        loading = tuple(
            LoadStep(n, "skipped" if n == "pose3d" else "ok", "fake")
            for n in _LOAD_NAMES
        )
        if waiting:  # mirror the real engine: models done, camera step waits
            loading = tuple(
                LoadStep(st.name, "loading", "waiting for phone — scan the QR")
                if st.name == "camera"
                else st
                for st in loading
            )
        return EngineSnapshot(
            status="loading" if waiting and self._status == "ready" else self._status,
            loading=loading,
            error=None,
            elapsed_s=elapsed,
            camera=CameraStage(
                connected=not waiting,
                frame_w=frame.shape[1],
                frame_h=frame.shape[0],
                fps=0.0 if waiting else 30.0,
                frame_seq=0 if waiting else self._seq,
                jpeg=None if waiting else to_jpeg(frame, self.config.jpeg_max_width),
                **self._camera_link(),
            ),
            pose=PoseStage(
                ok=True,
                keypoints=kps,
                scores=scores,
                mean_score=float(np.mean(scores)),
                view="front",
                view_ok=True,
                infer_ms=18.4,
                overlay_jpeg=to_jpeg(
                    draw_pose_overlay(frame, kps, scores), self.config.jpeg_max_width
                ),
                rig_3d=self._rig(now),
                rig_conf=h36m_joint_confidences(scores),
                lift_ms=42.0,
            ),
            scoring=ScoringStage(
                exercise_name=f"neck_stretch_{side or 'left'}",
                exercise_th="ยืดคอด้านซ้าย" if side != "right" else "ยืดคอด้านขวา",
                side=side,
                measured_deg=tilt,
                raw_tilt_deg=tilt + 1.2,
                target_deg=target,
                tolerance_deg=tol,
                dead_zone_deg=5.0,
                max_error_deg=25.0,
                baseline_tilt_deg=1.2,
                in_target=in_target,
                violations=violations,
                set_index=set_index,
                in_target_ms=int(prog * self.config.routine.hold_s * 1000 * 0.85),
                drift_count=set_index,
                live_score=self._score(set_index),
                live_multiplier=0.84 if in_target else 0.42,
                set_scores=set_scores,
            ),
            llm=LLMStage(
                submits=self._seq // 8,
                results=max(0, self._seq // 8 - 1),
                busy=False,
                last_kind="live",
                last_prompt="ผู้ใช้กำลังทำท่า ยืดคอด้านซ้าย (สถานะ: holding …)",
                last_text=_FAKE_COACHING[self.language][(self._seq // 8) % 3],
                last_latency_ms=1180.0,
            ),
            voice=VoiceStage(
                engine="fake", speaking=False, clips=(), language=self.language
            ),
            routine=RoutineStage(
                phase=phase,
                set_index=set_index,
                sets_total=self.config.routine.sets,
                side=side,
                next_side=self._next_side(set_index),
                position_progress=1.0,
                countdown_value=countdown,
                hold_elapsed_s=prog * self.config.routine.hold_s,
                hold_remaining_s=remaining,
                t0=self._t0,
                paused=self.paused,
                summary_text=(
                    _FAKE_SUMMARY[self.language] if phase == "summary" else ""
                ),
            ),
            last_event_seq=self._events.last_seq(),
            seq=self._seq,
        )

    # -- internals --------------------------------------------------------

    def _phase_at(self, now: float):
        cfg = self.config.routine
        if self._t0 is None:
            return "setup", None, 0, 0.0, cfg.hold_s, cfg.countdown_s
        elapsed = now - self._t0
        for entry in self._timeline:
            start, end = entry.offset_s, entry.offset_s + entry.duration_s
            if start <= elapsed < end:
                frac = (elapsed - start) / max(entry.duration_s, 1e-9)
                countdown = max(1, cfg.countdown_s - int(elapsed - start))
                return (
                    entry.kind,
                    entry.side,
                    entry.set_index if entry.set_index is not None else 0,
                    frac,
                    (end - elapsed),
                    countdown,
                )
        self._status = "finished"
        return "done", None, cfg.sets - 1, 1.0, 0.0, 1

    def _emit_events(self, now, phase, set_index, side) -> None:
        """Fire each planned event exactly once, when its segment is entered."""
        if self._t0 is None:
            return
        elapsed = now - self._t0
        for entry in self._timeline:
            if elapsed < entry.offset_s or entry.key in self._seen_keys:
                continue
            self._seen_keys.add(entry.key)
            ts = self._t0 + entry.offset_s
            if entry.kind == "countdown":
                for n in (3, 2, 1):
                    self._events.append(
                        EventKind.COUNTDOWN, STAGE_ROUTINE, str(n), ts=ts
                    )
            elif entry.kind == "hold":
                self._events.append(
                    EventKind.SET_STARTED,
                    STAGE_ROUTINE,
                    f"set {(entry.set_index or 0) + 1} · {entry.side}",
                    data={"side": entry.side, "set_index": entry.set_index},
                    ts=ts,
                )
                self._events.append(
                    EventKind.TTS_CUE,
                    STAGE_VOICE,
                    CUES[self.language][f"start_{entry.side}"],
                    ts=ts,
                )
                mid = ts + entry.duration_s / 2.0
                self._events.append(
                    EventKind.TTS_SPEAK,
                    STAGE_VOICE,
                    _FAKE_COACHING[self.language][0],
                    ts=mid,
                )
            elif entry.kind == "transition":
                idx = entry.set_index or 0
                self._events.append(
                    EventKind.SET_COMPLETE,
                    STAGE_SCORING,
                    set_result_text(self.language, idx + 1, self._score(idx)),
                    data={"set_index": idx, "score": self._score(idx)},
                    ts=ts,
                )
                self._events.append(
                    EventKind.SWITCH_SIDES,
                    STAGE_ROUTINE,
                    CUES[self.language][f"switch_{entry.side}"],
                    ts=ts,
                )
            elif entry.kind == "summary":
                last = self.config.routine.sets - 1
                self._events.append(
                    EventKind.SET_COMPLETE,
                    STAGE_SCORING,
                    set_result_text(self.language, last + 1, self._score(last)),
                    data={"set_index": last, "score": self._score(last)},
                    ts=ts,
                )
                self._events.append(
                    EventKind.ROUTINE_COMPLETE,
                    STAGE_ROUTINE,
                    CUES[self.language]["done"],
                    ts=ts,
                )
                self._events.append(
                    EventKind.LLM_RESULT,
                    STAGE_LLM,
                    _FAKE_SUMMARY[self.language],
                    data={"kind": "summary", "latency_ms": 1400},
                    ts=ts,
                )

    def _tilt(self, now: float, side: Optional[str]):
        target = -35.0 if side != "right" else 35.0
        tol = 10.0
        if self._t0 is None or side is None:
            return 0.0, target, tol
        # Ease into the target, then wobble around it. Amplitude (12.0) is
        # deliberately > tol (10.0) so the wobble leaves the tolerance band for
        # part of each hold (~37% of each ~3.7s cycle, by construction below) —
        # a presenter rehearsing on `WORKOUT_UI_ENGINE=fake` must see the
        # amber/violation state, not just a permanently green one. Amplitude
        # stays close to tol so the rig still spends most of the hold in-band,
        # matching what a real hold looks like.
        elapsed = now - self._t0
        wobble = math.sin(elapsed * 1.7) * 12.0
        return target + wobble, target, tol

    def _score(self, set_index: int) -> int:
        return [86, 79, 91, 83][set_index % 4]

    def _sets_completed(self, now: float, phase: str, set_index: int) -> int:
        if phase in ("summary", "done"):
            return self.config.routine.sets
        if phase == "transition":
            return set_index + 1
        return set_index

    def _next_side(self, set_index: int) -> Optional[str]:
        order = self.config.routine.order
        nxt = set_index + 1
        return order[nxt] if nxt < len(order) else None

    def _rig(self, now: float) -> np.ndarray:
        """A static-ish H36M-17 rig with a gentle sway, purely for the 3D panel."""
        rig = np.zeros((17, 3), dtype=np.float32)
        heights = [
            0.0,
            -0.1,
            -0.5,
            -0.9,
            -0.1,
            -0.5,
            -0.9,
            0.2,
            0.45,
            0.6,
            0.72,
            0.42,
            0.2,
            0.0,
            0.42,
            0.2,
            0.0,
        ]
        xs = [
            0.0,
            -0.12,
            -0.14,
            -0.15,
            0.12,
            0.14,
            0.15,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.2,
            -0.28,
            -0.3,
            0.2,
            0.28,
            0.3,
        ]
        sway = math.sin(now * 0.8) * 0.04
        for i in range(17):
            rig[i] = (xs[i] + sway * (heights[i] + 1.0), heights[i], 0.0)
        return rig
