"""PipelineEngine — the whole neck-stretch pipeline on a daemon thread.

This is `src/app.py`'s loop with every OpenCV GUI call removed and every piece of
state published instead of drawn. It owns the camera, the models, the RoutineFSM,
the scoring accumulation, the LLM worker and the TTS worker; it publishes an
immutable EngineSnapshot, an append-only EventLog and a MetricSeries.

The `EngineDeps` injection seam exists so the whole thing can be exercised in a
test with no weights on disk.
"""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from analysis.angles import L_HIP, L_SHOULDER, NOSE, R_HIP, R_SHOULDER
from analysis.camera_view import classify_view
from analysis.rules_hold import (
    HoldAccumulator,
    frame_multiplier,
    score_frame,
    score_hold,
)
from analysis.types import (
    HoldAnalysis,
    HoldState,
    LiveSnapshot,
    PoseFrame,
    RuleViolation,
)
from calibration import BaselinePose, CalibrationError, calibrate_from_samples
from engine.audio_archive import AudioArchive, encode_mp3
from engine.encode import mirror, to_jpeg
from engine.events import (
    STAGE_CAMERA,
    STAGE_LLM,
    STAGE_POSE,
    STAGE_ROUTINE,
    STAGE_SCORING,
    STAGE_SYSTEM,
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
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight
from feedback.languages import build_prompt, check_language, fallback_line, hint
from feedback.worker import LLMWorker
from routine import (
    EV_COUNTDOWN,
    EV_POSITION_OK,
    EV_ROUTINE_COMPLETE,
    EV_SET_COMPLETE,
    EV_SET_STARTED,
    EV_SWITCH_SIDES,
    RoutineConfig,
    RoutineFSM,
    RoutinePhase,
)

log = logging.getLogger(__name__)

_REQUIRED_KPS = (NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
_KP_FLOOR = 0.3
_LIFT_INTERVAL_S = 1.0 / 6.0
_FRAME_PERIOD_S = 1.0 / 30.0
_JPEG_INTERVAL_S = 1.0 / 30.0  # the camera panel polls at 30 Hz
_CAMERA_INFO_INTERVAL_S = 0.5
_WAITING_FOR_PHONE = "waiting for phone — scan the QR"
# After a finished routine, a phone gone this long (app killed, Wi-Fi off) counts
# as disconnected; a shorter gap keeps the results on screen.
_FINISHED_GONE_S = 10.0
_PHONE_WAIT_SLICE_S = 0.25
_POSITION_NUDGE_S = 6.0  # seconds without a usable pose before a spoken hint
_COUNT_MAX_DELAY_S = 0.5  # a countdown number this late is skipped
_STEADY_WINDOW_S = 1.0  # coaching follows the median angle over this window
_SUMMARY_LLM_WAIT_S = 4.0  # then the rule-based summary is spoken instead

# Fixed Thai cue phrases, pre-synthesized at startup so they play instantly.
CUE_PHRASES = {
    "count_3": "สาม",
    "count_2": "สอง",
    "count_1": "หนึ่ง",
    "get_ready": "นั่งตัวตรง มองกล้องนิ่ง ๆ นะคะ",
    "step_back": "ถอยห่างกล้องอีกนิด ให้เห็นถึงเอวนะคะ",
    "start_left": "ค่อย ๆ เอียงศีรษะไปทางซ้ายค่ะ",
    "start_right": "ค่อย ๆ เอียงศีรษะไปทางขวาค่ะ",
    "switch_left": "กลับมาตรงกลาง ต่อไปด้านซ้ายค่ะ",
    "switch_right": "กลับมาตรงกลาง ต่อไปด้านขวาค่ะ",
    "done": "เก่งมากค่ะ ครบทุกเซ็ตแล้ว",
    "face_camera": "หันหน้าเข้าหากล้องนะคะ",
    "language": "ใช้เสียงภาษาไทยนะคะ",  # spoken when the user picks this language
}
CUE_PHRASES_EN = {
    "count_3": "Three",
    "count_2": "Two",
    "count_1": "One",
    "get_ready": "Sit up straight and look at the camera.",
    "step_back": "Move back until I can see your waist.",
    "start_left": "Slowly tilt your head to the left.",
    "start_right": "Slowly tilt your head to the right.",
    "switch_left": "Head back up. Left side next.",
    "switch_right": "Head back up. Right side next.",
    "done": "Great job! All sets are done.",
    "face_camera": "Please face the camera.",
    "language": "English coaching is on.",
}


def _standard_lines(language: str) -> dict[str, str]:
    """The coach's fixed lines (what the rules say when the LLM's wording is
    rejected), cached like the cues so they play without a synthesis wait."""
    lines: dict[str, str] = {}
    for ex in (NeckStretchLeft, NeckStretchRight):
        english = language == "en"
        prompt = ex.prompt_en if english else ex.prompt
        for joint in ex.target.joints:
            more = f"{joint.detail_en}." if english else f"{joint.detail_th}นะคะ"
            over = (
                f"{joint.over_detail_en}." if english else f"{joint.over_detail_th}นะคะ"
            )
            lines[f"more_{ex.target.side}"] = more
            lines["ease_back"] = over
        for i, line in enumerate(prompt.good_lines):
            lines[f"good_{i + 1}"] = line
        lines["nearly_done"] = prompt.nearly_done_line
    return lines


CUE_PHRASES.update(_standard_lines("th"))
CUE_PHRASES_EN.update(_standard_lines("en"))
CUES = {"th": CUE_PHRASES, "en": CUE_PHRASES_EN}
# Both languages are synthesized at startup, so switching is instant.
ALL_CUES = {**CUE_PHRASES, **{f"en_{k}": v for k, v in CUE_PHRASES_EN.items()}}


def set_result_text(language: str, number: int, score: int) -> str:
    """The set-result toast on the phone (and the Log page line)."""
    if language == "en":
        return f"Set {number}: {score}/100"
    return f"เซ็ตที่ {number} ได้ {score}/100"


_SESSION_TITLE_TH = "ยืดคอด้านซ้ายและขวา"
SUPPORTED_EXERCISES = ("neck_stretch",)
SUPPORTED_SOURCES = ("webcam", "ip", "phone")


class EngineStartupError(RuntimeError):
    """A stage could not start. Carries a hint the presenter can act on."""


_STARTUP_HINTS = {
    "camera": "check the camera is not in use by another app; with the `ip` "
    "source selected in the control bar, confirm the phone URL opens in a browser",
    "pose2d": "run `uv run python scripts/download_models.py` to fetch the "
    "RTMPose/YOLOX ONNX weights",
    "pose3d": "re-clone MotionBERT into vendor/motionbert (visualization only; "
    "the demo runs without it)",
    "llm": "the Thai coach runs on the machine-local `local-mtp` endpoint "
    "(Qwen3.5-9B, port 8001): make sure `local-mtp` is on PATH and run "
    "`local-mtp 9b`; if the 125B `flash` model is resident, `local-mtp stop "
    "flash` first; `local-mtp status` / `local-mtp logs 9b` show why it failed",
    "tts": "run `uv run python scripts/download_models.py` to fetch "
    "models/voxcpm2/8bit, or switch the Voice selector to `gemini`",
    "phone": "open the KlaiSen app on the phone and scan the QR on the camera "
    "panel (phone and Mac on the same Wi-Fi). On a network that blocks devices "
    "from reaching each other, plug the phone in over USB, run `adb reverse "
    "tcp:8765 tcp:8765` and pick the app's USB preset instead",
}


@dataclass(frozen=True)
class EngineConfig:
    source: str = "webcam"  # webcam | ip (IP Webcam app) | phone (KlaiSen thin client)
    url: Optional[str] = None
    rotate: int = 0  # clockwise degrees applied to ip-webcam frames (0/90/180/270)
    # source="phone": the mobile gateway's port, and how long the engine waits
    # (after the models are loaded) for the phone to connect before giving up.
    stream_port: int = 8765
    phone_connect_timeout_s: float = 600.0
    width: int = 1280
    height: int = 720
    tts: str = "voxcpm"
    tts_timesteps: int = 10
    exercise_key: str = "neck_stretch"
    language: str = "th"  # the coach's language at start; engine.set_language() later
    routine: RoutineConfig = field(default_factory=RoutineConfig)
    runs_dir: Path = Path("runs")
    # MotionBERT lift is off for the demo: it was visualization-only and
    # unreliable for seated framing; step 3 now plots the 2D COCO-17 skeleton.
    enable_3d: bool = False
    jpeg_max_width: int = 960
    jpeg_quality: int = 72
    # Coaching cadence inside a hold: the first line waits until the user has had
    # time to move into the stretch, then there is one line per interval.
    live_first_delay_s: float = 4.0
    live_submit_interval_s: float = 5.5
    # Fixed cue clips persist here across launches (see TTSWorker.precache);
    # None disables the cache and re-synthesizes every cue on each start.
    tts_cue_cache_dir: Optional[Path] = Path("models/tts_cue_cache")

    def validate(self) -> "EngineConfig":
        if self.source not in SUPPORTED_SOURCES:
            raise ValueError(
                f"source must be one of {', '.join(SUPPORTED_SOURCES)}, got {self.source!r}"
            )
        if self.source == "ip" and not self.url:
            raise ValueError(
                "source 'ip' requires a url (e.g. http://192.168.1.42:8080/video)"
            )
        if self.rotate not in (0, 90, 180, 270):
            raise ValueError(f"rotate must be 0, 90, 180 or 270, got {self.rotate}")
        check_language(self.language)
        if self.exercise_key not in SUPPORTED_EXERCISES:
            raise ValueError(
                f"exercise '{self.exercise_key}' is not implemented yet; "
                f"supported: {', '.join(SUPPORTED_EXERCISES)}"
            )
        return self


@dataclass(frozen=True)
class EngineDeps:
    """Factories for everything heavy. Swapped wholesale in tests."""

    make_capture: Callable[[EngineConfig], object]
    make_pose2d: Callable[[], object]
    make_pose3d: Callable[[], tuple]
    make_llm: Callable[[], object]
    make_tts: Callable[[EngineConfig], object]
    audio_player: Optional[Callable[[bytes, str], None]] = None
    encoder: Callable[..., bool] = encode_mp3


def default_deps() -> EngineDeps:
    """The real pipeline. Imports are deferred so tests never touch the weights."""

    def _capture(cfg: EngineConfig):
        from camera import build_capture

        return build_capture(
            cfg.source,
            cfg.url,
            width=cfg.width,
            height=cfg.height,
            rotate=cfg.rotate,
            port=cfg.stream_port,
        )

    def _pose2d():
        from pose2d import Pose2D

        return Pose2D()

    def _pose3d():
        try:
            from pose3d import Pose3D, Pose3DBuffer, coco17_to_h36m17

            return Pose3D(), Pose3DBuffer, coco17_to_h36m17
        except Exception:
            return None, None, None

    def _llm():
        from feedback.llm import ThaiCoachLLM

        return ThaiCoachLLM()

    def _tts(cfg: EngineConfig):
        from feedback.tts import GeminiTTS

        if cfg.tts == "gemini":
            return GeminiTTS()
        from feedback.voxcpm_tts import VoxCPMTTS

        tts = VoxCPMTTS(timesteps=cfg.tts_timesteps)
        if not tts.available:
            return GeminiTTS()
        tts.warmup()
        return tts

    return EngineDeps(
        make_capture=_capture,
        make_pose2d=_pose2d,
        make_pose3d=_pose3d,
        make_llm=_llm,
        make_tts=_tts,
    )


class _TimedLLM:
    """Wraps ThaiCoachLLM so the worker thread reports latency + text without
    LLMWorker having to know about events.

    `LLMWorker._loop` swallows exceptions from generate() and stores
    "[LLM error: ...]" as the latest text, so without the except branch below a
    failing model would leave `LLMStage.busy` stuck at True forever. We report
    the same error text through on_result, then re-raise so the worker's own
    handling is unchanged."""

    def __init__(self, llm, on_result):
        self._llm = llm
        self._on_result = on_result

    def generate(self, payload, **kwargs):
        t0 = time.perf_counter()
        try:
            text = self._llm.generate(payload, **kwargs)
        except Exception as e:
            self._on_result(
                payload, f"[LLM error: {e}]", (time.perf_counter() - t0) * 1000.0
            )
            raise
        self._on_result(payload, text, (time.perf_counter() - t0) * 1000.0)
        return text


class PipelineEngine:
    """Owns the pipeline. Call start(), then begin_routine() when the user hits
    Start; read state with snapshot() / events_since() / metrics()."""

    def __init__(
        self,
        config: EngineConfig,
        deps: Optional[EngineDeps] = None,
        session: Optional[SessionPaths] = None,
    ):
        self.config = config.validate()
        self._deps = deps or default_deps()
        self._session = session or SessionPaths.create(config.runs_dir)
        self._events = EventLog(path=self._session.events_path)
        self._metrics = MetricSeries()
        self._archive = AudioArchive(
            self._session.audio_dir, encoder=self._deps.encoder
        )
        self._timeline = plan_timeline(config.routine)

        self._lock = threading.Lock()
        self._snapshot = EngineSnapshot.empty()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._start_requested = False
        self._paused = False
        self._stopped = False
        self._routine_started = False  # in this session
        # Payloads submitted in this session; a reply to any other is stale.
        self._payloads: list = []
        # Coach voice on the phone: set by whoever owns the gateway (duck-typed,
        # so src/engine never imports src/mobile). sink(audio, suffix, kind) ->
        # seconds if the phone took the clip, None to play it on the Mac.
        self._audio_sink: Optional[Callable[[bytes, str, str], Optional[float]]] = None
        self._audio_kind = "cue"  # kind of the clip TTSWorker is about to play
        self._audio_stop = threading.Event()

        # Pipeline objects, populated by _load().
        self._cap = None
        self._pose = None
        self._lifter = None
        self._buffer_cls = None
        self._coco_to_h36m = None
        self._llm_worker: Optional[LLMWorker] = None
        self._tts_worker = None
        self._exercises = {"left": NeckStretchLeft(), "right": NeckStretchRight()}

        # Mutable stage state, published under _lock.
        self._load_steps: list[LoadStep] = [
            LoadStep(n) for n in ("camera", "pose2d", "pose3d", "llm", "tts")
        ]
        self._status = "idle"
        self._error: Optional[str] = None
        self._llm_stage = LLMStage()
        self._language = config.language
        self._voice_stage = VoiceStage(engine=config.tts, language=config.language)
        self._snap_seq = 0
        # Camera link state for snapshots. `_camera_info` caches the capture's
        # optional `status()` (phone source: pairing URLs + link stats), refreshed
        # at most every _CAMERA_INFO_INTERVAL_S — it is not free to compute.
        self._camera_connected = False
        self._camera_info: dict = {}
        self._camera_info_ts = 0.0

    # ---------------------------------------------------------------- public

    def start(self) -> None:
        """Spawn the pipeline thread. One-shot: a stopped engine, or one whose
        thread is still alive, is never restarted — build a new PipelineEngine
        instead. (Re-running would open a second camera + second LLM worker.)"""
        if self._stopped or (self._thread is not None and self._thread.is_alive()):
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="PipelineEngine", daemon=True
        )
        self._thread.start()

    def begin_routine(self) -> None:
        self._start_requested = True

    def pause(self) -> None:
        """Freeze the routine clock. Camera, pose and the 3D rig keep
        streaming so the panels stay live; the FSM, hold scoring, live LLM
        nudges and TTS cues all stop advancing until `resume()`. Event
        timestamps stay wall-clock, so a marker logged after a pause lands
        later on the timeline strip by the paused duration."""
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused

    def stop(self) -> None:
        """Idempotent. Blocks until the pipeline thread has fully unwound —
        including a `_load()` that is mid-way through a slow model load — so
        teardown never races a loader that is about to create a worker."""
        self._running = False
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            while thread.is_alive():
                thread.join(1.0)
        self._teardown()

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, code: str) -> None:
        """Switch the coach's language, at any time and from any thread: the
        next cue and the next coaching line use it. Idempotent."""
        check_language(code)
        with self._lock:
            if code == self._language:
                return
            self._language = code
            self._voice_stage = replace(self._voice_stage, language=code)
            # The line on screen is in the old language.
            self._llm_stage = replace(self._llm_stage, last_text="")
            # Publish now: outside the frame loop (loading, finished) nothing
            # else would, and the dashboard and phone would show the old choice.
            self._snap_seq += 1
            self._snapshot = replace(
                self._snapshot,
                voice=self._voice_stage,
                llm=self._llm_stage,
                seq=self._snap_seq,
            )
        self._events.append(EventKind.LANGUAGE_CHANGED, STAGE_VOICE, code)
        if self._status == "ready" and self._tts_worker is not None:
            self._play_cue("language")

    def _play_cue(self, key: str, max_delay_s: Optional[float] = None) -> None:
        prefix = "en_" if self._language == "en" else ""
        self._tts_worker.play_cue(f"{prefix}{key}", max_delay_s=max_delay_s)

    def snapshot(self) -> EngineSnapshot:
        with self._lock:
            return self._snapshot

    def events_since(self, seq: int):
        return self._events.since(seq)

    def metrics(self) -> MetricSeries:
        return self._metrics

    def session(self) -> SessionPaths:
        return self._session

    def timeline(self):
        return self._timeline

    def clips(self):
        return self._archive.clips()

    # --------------------------------------------------------------- private

    def _set_step(self, name: str, status: str, detail: str = "") -> None:
        self._load_steps = [
            LoadStep(s.name, status, detail) if s.name == name else s
            for s in self._load_steps
        ]

    def _stage(self, name: str, fn):
        """Run one load stage, attributing a failure to its step and turning it
        into an actionable EngineStartupError. `pose3d` does not use this — it
        degrades to `failed` without raising, since the demo runs without it."""
        self._set_step(name, "loading")
        self._publish_idle()
        try:
            result = fn()
        except Exception as exc:
            self._set_step(name, "failed", str(exc))
            self._publish_idle()
            raise EngineStartupError(
                f"{name} failed to load: {exc}. Hint: {_STARTUP_HINTS[name]}"
            ) from exc
        return result

    def _run(self) -> None:
        try:
            self._load()
        except Exception as exc:  # pragma: no cover - environment dependent
            self._status = "error"
            self._error = str(exc)
            self._events.append(EventKind.ERROR, STAGE_SYSTEM, str(exc))
            self._publish_idle()
            return
        if not self._running:
            return  # stop() arrived during _load(); _aborted() already published
        try:
            # One pass per phone: when the user disconnects it, go back to the
            # pairing screen and wait for the next one. Other sources run once.
            while self._loop():
                self._reset_for_next_phone()
                if not self._wait_for_phone():
                    return  # stop() arrived while waiting
                self._status = "ready"
                self._publish_idle()
        except Exception as exc:  # pragma: no cover - environment dependent
            self._status = "error"
            self._error = str(exc)
            self._events.append(EventKind.ERROR, STAGE_SYSTEM, str(exc))
            self._publish_idle()

    def _aborted(self) -> bool:
        """True once stop() was called mid-load. Each load step checks this so
        a stop during a 30 s model load returns promptly and, crucially, never
        goes on to spawn the LLM/TTS worker threads after teardown ran."""
        if self._running:
            return False
        self._status = "stopped"
        self._publish_idle()
        return True

    def _load(self) -> None:
        self._status = "loading"
        self._publish_idle()

        def _open_camera():
            cap = self._deps.make_capture(self.config)
            cap.start()
            return cap

        self._cap = self._stage("camera", _open_camera)
        if self._is_phone_source():
            # The gateway is listening and the QR is on the camera panel; the
            # models load while the user pairs. `_wait_for_phone()` at the end
            # of `_load` is the gate (and flips this step to ok).
            self._set_step("camera", "loading", _WAITING_FOR_PHONE)
            self._refresh_camera_info(force=True)
        else:
            self._set_step("camera", "ok", self.config.url or "device 0")
            self._camera_connected = True
            self._events.append(
                EventKind.CAMERA_CONNECTED, STAGE_CAMERA, self.config.source
            )
        self._publish_idle()
        if self._aborted():
            return

        self._pose = self._stage("pose2d", self._deps.make_pose2d)
        self._set_step("pose2d", "ok", "RTMPose-m + YOLOX-m (CoreML)")
        self._publish_idle()
        if self._aborted():
            return

        self._set_step("pose3d", "loading")
        self._publish_idle()
        if self.config.enable_3d:
            self._lifter, self._buffer_cls, self._coco_to_h36m = (
                self._deps.make_pose3d()
            )
            if self._lifter is None:
                self._set_step("pose3d", "failed", "MotionBERT unavailable")
            else:
                self._set_step("pose3d", "ok", "MotionBERT-Lite (visualization only)")
        else:
            self._set_step("pose3d", "skipped", "2D-only demo")
        self._publish_idle()
        if self._aborted():
            return

        def _make_llm():
            llm = self._deps.make_llm()
            llm.warmup()
            return llm

        llm = self._stage("llm", _make_llm)
        if self._aborted():
            return
        self._llm_worker = LLMWorker(_TimedLLM(llm, self._on_llm_result))
        self._llm_worker.start()
        # The real client reports which endpoint it talks to and whether it had
        # to start it; test doubles carry neither, so fall back to the defaults.
        llm_label = getattr(llm, "label", LLMStage().model)
        server_status = getattr(llm, "server_status", None)
        with self._lock:
            self._llm_stage = replace(self._llm_stage, model=llm_label)
        self._set_step(
            "llm",
            "ok",
            f"{llm_label} · {server_status}" if server_status else llm_label,
        )
        self._publish_idle()
        if self._aborted():
            return

        def _make_tts_worker():
            from feedback.tts import TTSWorker

            tts_worker = TTSWorker(
                self._deps.make_tts(self.config),
                on_clip=self._on_clip,
                player=self._play_audio,
                on_play=self._on_play,
            )
            hits = tts_worker.precache(
                ALL_CUES, cache_dir=self.config.tts_cue_cache_dir
            )
            return tts_worker, hits

        tts_worker, cue_hits = self._stage("tts", _make_tts_worker)
        if self._aborted():
            return
        self._tts_worker = tts_worker
        self._tts_worker.start()
        self._set_step(
            "tts",
            "ok",
            f"{self.config.tts} · {cue_hits}/{len(ALL_CUES)} cues from cache",
        )

        # Move everything allocated so far (the VoxCPM / MotionBERT parameter
        # trees, ONNX sessions, ...; the Qwen coach lives in the local-mtp
        # server process, not here) into the GC's permanent
        # generation. A full collection otherwise walks all of it and holds the
        # GIL ~70-110 ms — long enough to stall `_loop` between ONNX calls.
        # Streamlit's per-rerun collection is disabled separately (see
        # `main.py`); this keeps the *automatic* gen-2 collections that any
        # thread can trigger cheap too. Weights live for the whole process, so
        # nothing collectable is lost. docs/perf/2026-08-30-streamlit-gc-stall.md
        gc.collect()
        gc.freeze()

        if self._is_phone_source() and not self._wait_for_phone(
            self.config.phone_connect_timeout_s
        ):
            return  # stop() arrived while waiting

        self._status = "ready"
        self._events.append(EventKind.MODEL_LOADED, STAGE_SYSTEM, "all models ready")
        self._publish_idle()

    # ----------------------------------------------------------- phone source

    def _is_phone_source(self) -> bool:
        """A capture that can wait for its client (the Android thin client's
        `StreamCapture`). Duck-typed so tests can fake it."""
        return callable(getattr(self._cap, "wait_for_client", None))

    def _refresh_camera_info(self, force: bool = False) -> None:
        status_fn = getattr(self._cap, "status", None)
        if not callable(status_fn):
            return
        now = time.monotonic()
        if not force and now - self._camera_info_ts < _CAMERA_INFO_INTERVAL_S:
            return
        try:
            self._camera_info = dict(status_fn())
        except Exception:  # pragma: no cover - diagnostics must never kill the loop
            return
        self._camera_info_ts = now

    def _camera_fields(self) -> dict:
        """CameraStage fields that come from the capture's `status()`."""
        info = self._camera_info
        if not info:
            return {}
        return {
            "client": info.get("device"),
            "pair_url": info.get("pair_url"),
            "usb_pair_url": info.get("usb_pair_url"),
            "link": {
                k: info.get(k)
                for k in (
                    "uplink_fps",
                    "kbps",
                    "rtt_ms",
                    "overwritten",
                    "last_frame_age_s",
                )
            },
        }

    def _on_phone_connected(self) -> None:
        self._camera_connected = True
        self._refresh_camera_info(force=True)
        device = self._camera_info.get("device") or "phone"
        self._set_step("camera", "ok", f"phone · {device}")
        self._events.append(
            EventKind.CAMERA_CONNECTED, STAGE_CAMERA, f"phone · {device}"
        )

    def _phone_left(self) -> bool:
        """True once after the user disconnected the phone on purpose."""
        take = getattr(self._cap, "take_departure", None)
        return callable(take) and bool(take())

    def _wait_for_phone(self, timeout: Optional[float] = None) -> bool:
        """Block (in short slices, so stop() stays prompt) until the phone has
        connected. False if stopped meanwhile; EngineStartupError on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self._phone_left()  # one that left before pairing is old news
            if self._cap.wait_for_client(_PHONE_WAIT_SLICE_S):
                break
            if self._aborted():
                return False
            self._refresh_camera_info()
            self._publish_idle()
            if deadline is not None and time.monotonic() >= deadline:
                msg = f"no phone connected within {timeout:.0f} s"
                self._set_step("camera", "failed", msg)
                self._publish_idle()
                raise EngineStartupError(
                    f"camera failed to load: {msg}. Hint: {_STARTUP_HINTS['phone']}"
                )
        if not self._camera_connected:
            self._on_phone_connected()
        return True

    def _wait_until_phone_leaves(self) -> bool:
        """Keep a finished routine's results up until its phone is gone. False
        when the engine is stopped, or the source is not a phone."""
        if not self._is_phone_source():
            return False
        gone_since: Optional[float] = None
        while self._running:
            if self._phone_left():
                return True
            here = self._cap.wait_for_client(_PHONE_WAIT_SLICE_S)
            if here != self._camera_connected:
                self._camera_connected = here
                self._refresh_camera_info(force=True)
                self._publish_idle()
            if here:
                gone_since = None
                time.sleep(_PHONE_WAIT_SLICE_S)
                continue
            now = time.monotonic()
            gone_since = gone_since or now
            if now - gone_since > _FINISHED_GONE_S:
                return True
        return False

    def _reset_for_next_phone(self) -> None:
        """Back to the pairing screen: same models, empty session. The coach's
        language is kept — it is a setting, not part of the session."""
        self._events.append(EventKind.CAMERA_LOST, STAGE_CAMERA, "phone disconnected")
        self._tts_worker.clear()
        self._llm_worker.clear()
        self._payloads = []
        self._start_requested = False
        self._paused = False
        self._buf3d_obj = None
        if self._routine_started:
            self._routine_started = False
            self._save_recordings()
            self._session = self._session.next()
            self._events.start_session(self._session.events_path)
            self._metrics = MetricSeries()
            self._archive = self._archive.for_new_session(self._session.audio_dir)
        self._camera_connected = False
        self._status = "loading"
        self._set_step("camera", "loading", _WAITING_FOR_PHONE)
        self._refresh_camera_info(force=True)
        with self._lock:
            self._llm_stage = LLMStage(model=self._llm_stage.model)
            self._voice_stage = replace(
                self._voice_stage, last_clip=None, clips=self._archive.clips()
            )
            self._snap_seq += 1
            self._snapshot = EngineSnapshot(
                status=self._status,
                loading=tuple(self._load_steps),
                camera=CameraStage(
                    source=self.config.source,
                    url=self.config.url,
                    **self._camera_fields(),
                ),
                llm=self._llm_stage,
                voice=self._voice_stage,
                last_event_seq=self._events.last_seq(),
                seq=self._snap_seq,
            )

    def _save_recordings(self) -> None:
        try:
            self._metrics.to_csv(self._session.metrics_path)
            self._archive.write_index()
        except Exception as exc:
            log.warning("could not save the session's recordings: %s", exc)

    def _on_llm_result(self, payload, text: str, latency_ms: float) -> None:
        if not any(p is payload for p in self._payloads):
            return  # asked for by a session that is over
        kind = "summary" if isinstance(payload, HoldAnalysis) else "live"
        with self._lock:
            self._llm_stage = replace(
                self._llm_stage,
                results=self._llm_stage.results + 1,
                busy=False,
                last_kind=kind,
                # A reply in the language the user just switched away from is
                # logged but not shown (the loop does not speak it either).
                last_text=(
                    text
                    if payload.language == self._language
                    else self._llm_stage.last_text
                ),
                last_latency_ms=latency_ms,
            )
        self._events.append(
            EventKind.LLM_RESULT,
            STAGE_LLM,
            text,
            data={"kind": kind, "latency_ms": round(latency_ms, 1)},
        )

    def _on_clip(
        self, audio: bytes, suffix: str, kind: str, text: str, key: Optional[str]
    ) -> None:
        """TTSWorker synthesis hook: archive only. Cues arrive here at precache
        time (before t0), so this must NOT emit TTS_CUE/TTS_SPEAK — those are
        play-time facts and live in _on_play. Cue files are named after their
        key (`0001_cue_count_3.mp3`) instead of a Thai-text slug."""
        clip = self._archive.save(
            audio, suffix, kind, text, ts=time.monotonic(), slug=key
        )
        with self._lock:
            self._voice_stage = replace(
                self._voice_stage, last_clip=clip, clips=self._archive.clips()
            )
        self._events.append(
            EventKind.AUDIO_SAVED,
            STAGE_VOICE,
            text,
            data={"clip_id": clip.clip_id, "kind": kind, "key": key, "path": clip.path},
        )

    def set_audio_sink(
        self, sink: Optional[Callable[[bytes, str, str], Optional[float]]]
    ) -> None:
        """Route spoken clips to another device (the phone). `sink(audio,
        suffix, kind)` returns the clip's duration in seconds when it took the
        clip, or None to have the Mac play it. None removes the sink."""
        self._audio_sink = sink

    def _play_audio(self, audio: bytes, suffix: str) -> None:
        """TTSWorker's player (worker thread). A clip the phone took is waited
        out for its duration, so cue pacing and the `speaking` flag are the
        same as when the Mac plays it; otherwise the Mac plays it."""
        sink = self._audio_sink
        if sink is not None:
            try:
                seconds = sink(audio, suffix, self._audio_kind)
            except Exception as exc:
                log.warning("audio sink failed, playing on the Mac: %s", exc)
                seconds = None
            if seconds is not None:
                self._audio_stop.wait(max(0.0, seconds))
                return
        if self._deps.audio_player is not None:
            self._deps.audio_player(audio, suffix)
        else:
            from feedback.tts import TTSWorker

            TTSWorker._afplay(audio, suffix)

    def _on_play(self, kind: str, text: str, key: Optional[str], started: bool) -> None:
        """TTSWorker playback hook (worker thread). Fires with started=True just
        before the speaker opens and started=False when playback returns, so the
        event timestamps line up with what the user actually heard and the
        VoiceStage.speaking flag is true only while audio is audible."""
        if started:
            self._audio_kind = kind
        with self._lock:
            self._voice_stage = replace(self._voice_stage, speaking=started)
        if not started:
            return
        self._events.append(
            EventKind.TTS_CUE if kind == "cue" else EventKind.TTS_SPEAK,
            STAGE_VOICE,
            text,
            data={"kind": kind, "key": key},
        )

    def _teardown(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._audio_stop.set()  # release a phone-played clip being waited out
        for obj, method in (
            (self._llm_worker, "stop"),
            (self._tts_worker, "stop"),
            (self._cap, "stop"),
        ):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        self._save_recordings()
        if self._status not in ("finished", "error"):
            self._status = "stopped"
            self._publish_idle()

    def _loop(self) -> bool:
        """Run one session, frame by frame. True when it ended because the phone
        disconnected and the next one should be waited for."""
        cfg = self.config
        fsm = RoutineFSM(cfg.routine)

        baseline: Optional[BaselinePose] = None
        calib_samples: list = []
        set_analyses: list[HoldAnalysis] = []
        cur: Optional[dict] = None

        last_processed_ts = -1.0
        kps = np.zeros((17, 2), dtype=np.float32)
        scores = np.zeros((17,), dtype=np.float32)
        view = classify_view(kps, scores)
        pose_ready = False
        infer_ms = 0.0
        lift_ms = 0.0
        last_rig = None
        last_lift_ts = 0.0
        last_jpeg_ts = 0.0
        cam_jpeg = None
        overlay_jpeg = None
        frame_times: list[float] = []
        frame_seq = 0

        last_frame_ts = time.monotonic()
        last_live_submit = 0.0
        view_bad_since: Optional[float] = None
        view_nudge_ts = 0.0
        summary_submit_ts = 0.0
        spoke_summary = False
        summary_payload: Optional[HoldAnalysis] = None
        summary_text = ""
        position_nudge_ts = 0.0
        t0: Optional[float] = None
        paused_total = 0.0  # wall-clock seconds spent paused so far
        pause_started: Optional[float] = None
        reconnectable = bool(getattr(self._cap, "reconnectable", False))
        camera_lost = False
        last_iter_now = time.monotonic()  # last loop pass that had a frame

        while self._running:
            read = self._cap.read_latest_with_ts(timeout=2.0)
            now = time.monotonic()
            if self._phone_left():
                if fsm.phase is RoutinePhase.SUMMARY:
                    self._write_manifest(set_analyses, summary_text)
                return True
            if read is None:
                if not reconnectable:
                    self._events.append(
                        EventKind.CAMERA_LOST, STAGE_CAMERA, "no frame for 2s"
                    )
                    self._camera_connected = False
                    self._status = "error"
                    self._error = "camera stopped delivering frames"
                    self._publish_idle()
                    return False
                # Phone dropped / froze: survivable. Pause the routine (if it is
                # under way) and keep waiting for frames.
                if not camera_lost:
                    camera_lost = True
                    self._camera_connected = False
                    routine_live = fsm.phase not in (
                        RoutinePhase.SETUP,
                        RoutinePhase.SUMMARY,
                        RoutinePhase.DONE,
                    )
                    if routine_live and not self._paused:
                        self._paused = True
                        if pause_started is None:
                            # Rewind to the last frame: the seconds spent
                            # detecting the gap must not count as routine time.
                            pause_started = last_iter_now
                    self._events.append(
                        EventKind.CAMERA_LOST,
                        STAGE_CAMERA,
                        "phone stream lost — routine paused"
                        if routine_live
                        else "phone stream lost",
                    )
                self._refresh_camera_info()
                self._publish_gap()
                continue
            if camera_lost:
                camera_lost = False
                self._camera_connected = True
                self._refresh_camera_info(force=True)
                self._events.append(
                    EventKind.CAMERA_CONNECTED,
                    STAGE_CAMERA,
                    "phone stream back — press ▶ to resume",
                )
            last_iter_now = now
            frame, frame_ts = read

            if frame_ts != last_processed_ts:
                last_processed_ts = frame_ts
                frame_seq += 1
                t_infer = time.perf_counter()
                kps, scores = self._pose.infer(frame)
                infer_ms = (time.perf_counter() - t_infer) * 1000.0
                view = classify_view(kps, scores)
                pose_ready = self._pose_ready(scores, view)
                if self._buf3d is not None:
                    self._buf3d.push(self._coco_to_h36m(kps, scores))
                frame_times.append(now)  # one entry per NEW camera frame -> fps
                frame_times = [t for t in frame_times if now - t < 1.0]

            if (
                self._buf3d is not None
                and self._buf3d.ready()
                and (now - last_lift_ts) >= _LIFT_INTERVAL_S
            ):
                t_lift = time.perf_counter()
                try:
                    last_rig = self._buf3d.lift(frame.shape[0], frame.shape[1])
                except Exception as exc:  # pragma: no cover - MPS dependent
                    self._events.append(EventKind.ERROR, STAGE_POSE, f"3D lift: {exc}")
                lift_ms = (time.perf_counter() - t_lift) * 1000.0
                last_lift_ts = now

            if now - last_jpeg_ts >= _JPEG_INTERVAL_S:
                cam_jpeg = to_jpeg(mirror(frame), cfg.jpeg_max_width, cfg.jpeg_quality)
                overlay_jpeg = to_jpeg(
                    draw_pose_overlay(frame, kps, scores),
                    cfg.jpeg_max_width,
                    cfg.jpeg_quality,
                )
                last_jpeg_ts = now

            # Routine clock: wall-clock minus time spent paused. Everything
            # that belongs to the routine (FSM, hold accumulation, live LLM
            # cadence, metrics, `elapsed_s`) runs on `rnow`; camera / lift /
            # JPEG cadence above stays on the real `now`.
            paused = self._paused
            if paused:
                if pause_started is None:
                    pause_started = now
                rnow = pause_started - paused_total
            else:
                if pause_started is not None:
                    paused_total += now - pause_started
                    pause_started = None
                rnow = now - paused_total

            side = fsm.current_side
            view_ok = view in self._exercises["left"].target.valid_views
            in_target = False
            violations: list[RuleViolation] = []
            measured_deg = float("nan")
            raw_tilt_deg = float("nan")
            multiplier = float("nan")  # smoothstep score multiplier, this frame
            if view_ok:
                # Measure on EVERY frame the view allows -- not only during
                # HOLD -- so the angle panel tracks the head in real time from
                # the first frame (before Start, while positioning, between
                # sets). Both sides share the same measurement; only the
                # pass/fail scoring below is confined to the hold window.
                ex = self._exercises[side or "left"]
                pf = PoseFrame(rnow, kps, scores, frame.shape[:2])
                measured = ex.measure(pf, baseline=baseline)
                measured_deg = float(measured.get("head_lateral_tilt", float("nan")))
                raw_tilt_deg = measured_deg
                if (
                    baseline is not None
                    and not math.isnan(measured_deg)
                    and not math.isnan(baseline.head_lateral_tilt_deg)
                ):
                    raw_tilt_deg = measured_deg + baseline.head_lateral_tilt_deg
                if fsm.phase is RoutinePhase.HOLD and side is not None:
                    in_target, violations = score_frame(ex.target, measured)
                    multiplier = frame_multiplier(ex.target, measured)

            if fsm.phase is RoutinePhase.POSITIONING and pose_ready:
                calib_samples.append((kps, scores))

            if self._start_requested:
                self._start_requested = False
                self._routine_started = True
                fsm.start(rnow)
                self._status = "running"
                self._events.set_origin(rnow)
                self._events.append(
                    EventKind.SESSION_START, STAGE_ROUTINE, "routine started"
                )
                self._play_cue("get_ready")
                position_nudge_ts = rnow

            if fsm.phase is RoutinePhase.POSITIONING and not paused:
                # Say what is wrong instead of waiting in silence.
                if pose_ready:
                    position_nudge_ts = max(
                        position_nudge_ts, rnow - _POSITION_NUDGE_S / 2
                    )
                elif rnow - position_nudge_ts > _POSITION_NUDGE_S:
                    self._play_cue("step_back" if view_ok else "face_camera")
                    position_nudge_ts = rnow

            for ev in [] if paused else fsm.update(rnow, pose_ready, in_target):
                if ev.kind == EV_POSITION_OK:
                    t0 = rnow
                    self._events.append(
                        EventKind.POSITION_OK, STAGE_ROUTINE, "ตำแหน่งพร้อม"
                    )
                    try:
                        baseline = calibrate_from_samples(
                            calib_samples, min_clean_frames=30
                        )
                        self._events.append(
                            EventKind.CALIBRATED,
                            STAGE_SCORING,
                            f"neutral tilt {baseline.head_lateral_tilt_deg:+.1f}deg",
                            data={"samples": baseline.sample_count},
                        )
                    except CalibrationError as exc:
                        baseline = BaselinePose(0.0, 0.0, 0.0, 0, rnow)
                        self._events.append(
                            EventKind.CALIBRATION_FAILED, STAGE_SCORING, str(exc)
                        )
                elif ev.kind == EV_COUNTDOWN:
                    self._play_cue(f"count_{ev.value}", max_delay_s=_COUNT_MAX_DELAY_S)
                    self._events.append(
                        EventKind.COUNTDOWN, STAGE_ROUTINE, str(ev.value)
                    )
                elif ev.kind == EV_SET_STARTED:
                    self._play_cue(f"start_{ev.value}")
                    self._events.append(
                        EventKind.SET_STARTED,
                        STAGE_ROUTINE,
                        f"set {fsm.set_index + 1} · {ev.value}",
                        data={"side": ev.value, "set_index": fsm.set_index},
                    )
                    last_frame_ts = rnow
                    with self._lock:  # the last line was about the other side
                        self._llm_stage = replace(self._llm_stage, last_text="")
                    cur = {
                        "in_target_ms": 0,
                        "drift_count": 0,
                        "max_sev": {
                            j.name: 0.0 for j in self._exercises[ev.value].target.joints
                        },
                        "was_in_target": False,
                        "acc": HoldAccumulator(),
                        "off_s": {},  # (joint, direction) -> seconds out of band
                        "recent": deque(),  # (rnow, measured) for the steady angle
                        "snap": None,  # the live request awaiting its reply
                        "turn": 0,
                    }
                    last_live_submit = (
                        rnow - cfg.live_submit_interval_s + cfg.live_first_delay_s
                    )
                elif ev.kind == EV_SET_COMPLETE and cur is not None:
                    done_side = fsm.config.order[ev.value]
                    ex = self._exercises[done_side]
                    analysis = score_hold(
                        ex.name,
                        ex.target,
                        cur["acc"],
                        cur["in_target_ms"],
                        cur["drift_count"],
                        cur["max_sev"],
                        _main_directions(cur["off_s"]),
                    )
                    set_analyses.append(analysis)
                    self._events.append(
                        EventKind.SET_COMPLETE,
                        STAGE_SCORING,
                        set_result_text(self._language, ev.value + 1, analysis.score),
                        data={
                            "set_index": ev.value,
                            "score": analysis.score,
                            "in_target_ms": analysis.in_target_ms,
                            "drift_count": analysis.drift_count,
                            "mean_multiplier": round(analysis.mean_multiplier, 3),
                            "valid_ratio": round(analysis.valid_ratio, 3),
                            "measurable": analysis.measurable,
                        },
                    )
                    cur = None
                elif ev.kind == EV_SWITCH_SIDES:
                    self._play_cue(f"switch_{ev.value}")
                    self._events.append(
                        EventKind.SWITCH_SIDES,
                        STAGE_ROUTINE,
                        CUES[self._language][f"switch_{ev.value}"],
                        data={"next_side": ev.value},
                    )
                elif ev.kind == EV_ROUTINE_COMPLETE:
                    self._play_cue("done")
                    self._events.append(
                        EventKind.ROUTINE_COMPLETE,
                        STAGE_ROUTINE,
                        CUES[self._language]["done"],
                    )
                    agg = _aggregate(
                        set_analyses, self._exercises["left"].name, self._language
                    )
                    self._submit_llm(agg, self._exercises["left"], "summary")
                    summary_submit_ts = rnow
                    spoke_summary = False
                    summary_payload = agg
                    summary_text = ""

            live_score = 0
            if fsm.phase is RoutinePhase.HOLD and cur is not None and not paused:
                dt = rnow - last_frame_ts
                if in_target:
                    cur["in_target_ms"] += int(dt * 1000)
                if cur["was_in_target"] and not in_target:
                    cur["drift_count"] += 1
                    self._events.append(
                        EventKind.DRIFT,
                        STAGE_SCORING,
                        "หลุดจากช่วงเป้าหมาย",
                        data={"set_index": fsm.set_index},
                    )
                cur["was_in_target"] = in_target
                cur["acc"].add(dt, multiplier)
                if cur["acc"].scoring:  # the move-into-pose grace isn't a fault
                    for v in violations:
                        cur["max_sev"][v.name] = max(
                            cur["max_sev"].get(v.name, 0.0), v.severity
                        )
                        if v.direction:
                            off = (v.name, v.direction)
                            cur["off_s"][off] = cur["off_s"].get(off, 0.0) + dt

                ex = self._exercises[side] if side else self._exercises["left"]
                partial = score_hold(
                    ex.name,
                    ex.target,
                    cur["acc"],
                    cur["in_target_ms"],
                    cur["drift_count"],
                    cur["max_sev"],
                    _main_directions(cur["off_s"]),
                )
                live_score = partial.score
                if t0 is not None:
                    self._metrics.append(
                        rnow - t0,
                        measured_deg,
                        ex.target.joints[0].target_deg,
                        ex.target.joints[0].tolerance_deg,
                        in_target,
                        fsm.set_index,
                        live_score,
                    )

                # Coach on the median angle of the last second, not on one frame:
                # at the edge of the band a single frame flips many times a
                # second and the advice would flip with it.
                recent = cur["recent"]
                if not math.isnan(measured_deg):
                    recent.append((rnow, measured_deg))
                while recent and rnow - recent[0][0] > _STEADY_WINDOW_S:
                    recent.popleft()
                if recent and view_ok and side is not None:
                    steady_ok, steady_violations = score_frame(
                        ex.target,
                        {
                            ex.target.joints[0].name: float(
                                np.median([m for _, m in recent])
                            )
                        },
                    )
                    if rnow - last_live_submit >= cfg.live_submit_interval_s:
                        snap = LiveSnapshot(
                            exercise_name=ex.name,
                            state=(
                                HoldState.HOLDING if steady_ok else HoldState.DRIFTED
                            ),
                            progress_ratio=min(
                                1.0, fsm.hold_elapsed_s / fsm.config.hold_s
                            ),
                            current_violations=steady_violations,
                            remaining_s=fsm.hold_remaining_s,
                            turn=cur["turn"],
                            language=self._language,
                        )
                        self._submit_llm(snap, ex, "live")
                        cur["snap"] = snap
                        last_live_submit = rnow

                    snap = cur["snap"]
                    txt = self._llm_worker.latest_for(snap) if snap else None
                    if txt:
                        cur["snap"] = None
                        if snap.language == self._language and _directions(
                            snap.current_violations
                        ) == _directions(steady_violations):
                            if txt.startswith("[LLM error"):
                                txt = fallback_line(snap, ex)
                            # TTS_SPEAK fires in _on_play. The line must end
                            # before the hold does, or it delays the next cue.
                            self._tts_worker.submit_feedback(
                                txt, finish_by=now + fsm.hold_remaining_s
                            )
                            cur["turn"] += 1
                        else:  # moved, or switched language, since; ask again shortly
                            last_live_submit = rnow - cfg.live_submit_interval_s + 0.5

                if not view_ok:
                    if view_bad_since is None:
                        view_bad_since = rnow
                        self._events.append(
                            EventKind.VIEW_INVALID, STAGE_POSE, f"view={view.value}"
                        )
                    elif rnow - view_bad_since > 3.0 and rnow - view_nudge_ts > 5.0:
                        self._play_cue("face_camera")
                        view_nudge_ts = rnow
                else:
                    if view_bad_since is not None:
                        self._events.append(EventKind.VIEW_OK, STAGE_POSE, "framing ok")
                    view_bad_since = None

            if (
                fsm.phase is RoutinePhase.SUMMARY
                and not spoke_summary
                and summary_payload is not None
            ):
                t = self._llm_worker.latest_for(summary_payload)
                if (t and t.startswith("[LLM error")) or (
                    not t and rnow - summary_submit_ts > _SUMMARY_LLM_WAIT_S
                ):
                    t = fallback_line(summary_payload, self._exercises["left"])
                if t:
                    summary_text = t
                    self._tts_worker.submit_feedback(t)  # TTS_SPEAK fires in _on_play
                    spoke_summary = True

            last_frame_ts = rnow

            self._publish(
                fsm=fsm,
                t0=t0,
                now=rnow,
                frame=frame,
                frame_seq=frame_seq,
                fps=len(frame_times),
                cam_jpeg=cam_jpeg,
                overlay_jpeg=overlay_jpeg,
                kps=kps,
                scores=scores,
                view=view,
                view_ok=view_ok,
                pose_ready=pose_ready,
                infer_ms=infer_ms,
                lift_ms=lift_ms,
                rig=last_rig,
                in_target=in_target,
                violations=violations,
                measured_deg=measured_deg,
                raw_tilt_deg=raw_tilt_deg,
                baseline=baseline,
                cur=cur,
                live_score=live_score,
                live_multiplier=multiplier,
                set_analyses=set_analyses,
                summary_text=summary_text,
                paused=paused,
            )

            if fsm.phase is RoutinePhase.DONE:
                self._finish(set_analyses, summary_text)
                return self._wait_until_phone_leaves()

            elapsed = time.monotonic() - now
            if elapsed < _FRAME_PERIOD_S:
                time.sleep(_FRAME_PERIOD_S - elapsed)
        return False

    @property
    def _buf3d(self):
        if getattr(self, "_buf3d_obj", None) is None:
            if (
                self._buffer_cls is not None
                and self._lifter is not None
                and self._coco_to_h36m is not None
            ):
                self._buf3d_obj = self._buffer_cls(self._lifter)
            else:
                self._buf3d_obj = None
        return self._buf3d_obj

    def _pose_ready(self, scores, view) -> bool:
        return (
            all(float(scores[i]) >= _KP_FLOOR for i in _REQUIRED_KPS)
            and view in self._exercises["left"].target.valid_views
        )

    def _submit_llm(self, payload, exercise, kind: str) -> None:
        prompt = build_prompt(payload, exercise)
        with self._lock:
            self._llm_stage = replace(
                self._llm_stage,
                submits=self._llm_stage.submits + 1,
                busy=True,
                last_kind=kind,
                last_prompt=prompt,
            )
        self._events.append(
            EventKind.LLM_SUBMIT, STAGE_LLM, kind, data={"prompt": prompt}
        )
        self._payloads.append(payload)
        self._llm_worker.submit(payload, exercise=exercise)

    def _write_manifest(self, set_analyses, summary_text: str) -> None:
        scores = [a.score for a in set_analyses]
        overall = round(sum(scores) / len(scores)) if scores else 0
        self._session.write_manifest(
            {
                "session_id": self._session.session_id,
                "exercise_key": self.config.exercise_key,
                "source": self.config.source,
                "tts": self.config.tts,
                "sets": len(scores),
                "set_scores": scores,
                "overall": overall,
                "summary_th": summary_text,
            }
        )

    def _finish(self, set_analyses, summary_text: str) -> None:
        self._write_manifest(set_analyses, summary_text)
        self._save_recordings()
        self._status = "finished"
        self._publish_idle()

    def _publish_idle(self) -> None:
        """Publish a snapshot outside the frame loop (loading / error / finish)."""
        camera = replace(
            self._snapshot.camera,
            source=self.config.source,
            url=self.config.url,
            connected=self._camera_connected,
            **self._camera_fields(),
        )
        with self._lock:
            self._snap_seq += 1
            self._snapshot = replace(
                self._snapshot,
                status=self._status,
                camera=camera,
                loading=tuple(self._load_steps),
                error=self._error,
                llm=self._llm_stage,
                voice=self._voice_stage,
                last_event_seq=self._events.last_seq(),
                seq=self._snap_seq,
            )

    def _publish_gap(self) -> None:
        """Publish while a reconnectable source has no frames: the camera shows
        disconnected (fps 0, last image kept) and the routine shows paused."""
        snap = self._snapshot
        camera = replace(
            snap.camera,
            connected=False,
            fps=0.0,
            **self._camera_fields(),
        )
        with self._lock:
            self._snap_seq += 1
            self._snapshot = replace(
                snap,
                camera=camera,
                routine=replace(snap.routine, paused=self._paused),
                llm=self._llm_stage,
                voice=self._voice_stage,
                last_event_seq=self._events.last_seq(),
                seq=self._snap_seq,
            )

    def _publish(self, **kw) -> None:
        if self._camera_info:
            self._refresh_camera_info()
        fsm = kw["fsm"]
        frame = kw["frame"]
        side = fsm.current_side
        ex = self._exercises[side] if side else self._exercises["left"]
        joint = ex.target.joints[0]
        cur = kw["cur"] or {}
        baseline = kw["baseline"]
        t0 = kw["t0"]
        with self._lock:
            self._snap_seq += 1
            self._snapshot = EngineSnapshot(
                status=self._status,
                loading=tuple(self._load_steps),
                error=self._error,
                elapsed_s=(kw["now"] - t0) if t0 is not None else 0.0,
                camera=CameraStage(
                    source=self.config.source,
                    url=self.config.url,
                    connected=True,
                    frame_w=frame.shape[1],
                    frame_h=frame.shape[0],
                    # NB: counts NEW camera frames in the last 1 s (frame_ts
                    # changed), not loop iterations — the loop spins faster
                    # than the camera and re-reads the same frame.
                    fps=float(kw["fps"]),
                    frame_seq=kw["frame_seq"],
                    jpeg=kw["cam_jpeg"],
                    **self._camera_fields(),
                ),
                pose=PoseStage(
                    ok=kw["pose_ready"],
                    keypoints=kw["kps"],
                    scores=kw["scores"],
                    mean_score=float(np.mean(kw["scores"])),
                    view=kw["view"].value,
                    view_ok=kw["view_ok"],
                    infer_ms=kw["infer_ms"],
                    overlay_jpeg=kw["overlay_jpeg"],
                    rig_3d=kw["rig"],
                    rig_conf=h36m_joint_confidences(kw["scores"]),
                    lift_ms=kw["lift_ms"],
                ),
                scoring=ScoringStage(
                    exercise_name=ex.name,
                    exercise_th=ex.display_th,
                    side=side,
                    measured_deg=kw["measured_deg"],
                    raw_tilt_deg=kw["raw_tilt_deg"],
                    target_deg=joint.target_deg,
                    tolerance_deg=joint.tolerance_deg,
                    dead_zone_deg=joint.dead_zone,
                    max_error_deg=joint.max_error,
                    baseline_tilt_deg=(
                        baseline.head_lateral_tilt_deg if baseline else None
                    ),
                    in_target=kw["in_target"],
                    violations=tuple(
                        replace(v, detail_th=hint(v, ex, self._language))
                        for v in kw["violations"]
                    ),
                    set_index=fsm.set_index,
                    in_target_ms=int(cur.get("in_target_ms", 0)),
                    drift_count=int(cur.get("drift_count", 0)),
                    live_score=kw["live_score"],
                    live_multiplier=kw["live_multiplier"],
                    set_scores=tuple(a.score for a in kw["set_analyses"]),
                ),
                llm=self._llm_stage,
                voice=self._voice_stage,
                routine=RoutineStage(
                    phase=fsm.phase.value,
                    set_index=fsm.set_index,
                    sets_total=fsm.config.sets,
                    side=side,
                    next_side=fsm.next_side,
                    position_progress=fsm.position_progress,
                    countdown_value=fsm.countdown_value,
                    hold_elapsed_s=fsm.hold_elapsed_s,
                    hold_remaining_s=fsm.hold_remaining_s,
                    t0=t0,
                    summary_text=kw["summary_text"],
                    paused=kw.get("paused", False),
                ),
                last_event_seq=self._events.last_seq(),
                seq=self._snap_seq,
            )


def _directions(violations: list[RuleViolation]) -> set[tuple[str, str]]:
    return {(v.name, v.direction) for v in violations}


def _main_directions(off_s: dict[tuple[str, str], float]) -> dict[str, str]:
    """Per joint, the direction it spent the most out-of-band time in."""
    return {
        name: direction
        for (name, direction), _ in sorted(off_s.items(), key=lambda kv: kv[1])
    }


def _aggregate(
    set_analyses: list[HoldAnalysis], exercise_name: str, language: str = "th"
) -> HoldAnalysis:
    """Session result: the mean of the per-set smoothstep scores, the worst
    violation per joint, and summed in-target time / drifts."""
    n = max(1, len(set_analyses))
    worst: dict[str, RuleViolation] = {}
    for a in set_analyses:
        for v in a.violations:
            if v.name not in worst or v.severity > worst[v.name].severity:
                worst[v.name] = v
    return HoldAnalysis(
        exercise_name=exercise_name,
        score=round(sum(a.score for a in set_analyses) / n),
        violations=list(worst.values()),
        in_target_ms=sum(a.in_target_ms for a in set_analyses),
        drift_count=sum(a.drift_count for a in set_analyses),
        mean_multiplier=sum(a.mean_multiplier for a in set_analyses) / n,
        valid_ratio=sum(a.valid_ratio for a in set_analyses) / n,
        measurable=all(a.measurable for a in set_analyses),
        title_th=_SESSION_TITLE_TH,
        language=language,
    )
