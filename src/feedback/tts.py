"""Thai text-to-speech for the neck-stretch demo.

GeminiTTS synthesizes via Google AI Studio (gemini-2.5-flash-preview-tts) and
falls back to the offline macOS `say -v Kanya` voice on any error, so the demo
never goes mute. TTSWorker plays audio on a background thread (afplay), with a
priority cue channel (pre-cached fixed phrases) and a drop-stale feedback
channel for live LLM coaching.
"""

from __future__ import annotations

import io
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
_GEMINI_VOICE = "Kore"  # multilingual prebuilt voice; handles Thai
_SAMPLE_RATE = 24000  # Gemini TTS returns 24kHz 16-bit mono PCM
_SAY_VOICE = "Kanya"  # macOS th_TH voice
_SAY_VOICE_EN = "Samantha"  # Kanya cannot read English
_THAI = re.compile(r"[\u0E00-\u0E7F]")


def _pcm_to_wav(pcm: bytes, sample_rate: int = _SAMPLE_RATE) -> bytes:
    """Wrap raw signed-16-bit mono PCM in a WAV container so afplay can play it."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _read_wav(audio: bytes) -> Optional[tuple[np.ndarray, int]]:
    """16-bit mono samples + rate, or None for anything else."""
    try:
        with wave.open(io.BytesIO(audio), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
                return None
            pcm = wf.readframes(wf.getnframes())
            return np.frombuffer(pcm, dtype=np.int16), wf.getframerate()
    except (wave.Error, EOFError):
        return None


def clip_seconds(audio: bytes) -> float:
    """Clip length; 0.0 when the bytes are not a readable WAV."""
    wav = _read_wav(audio)
    return len(wav[0]) / wav[1] if wav else 0.0


def trim_silence(audio: bytes, lead_s: float = 0.05, tail_s: float = 0.12) -> bytes:
    """Cut the silence VoxCPM2 leaves around short phrases (its "สอง" was 0.5 s
    of speech in a 2.9 s clip, which broke the 1 s countdown). Anything that is
    not a 16-bit mono WAV, or has no speech in it, is returned unchanged."""
    wav = _read_wav(audio)
    if wav is None or not len(wav[0]):
        return audio
    samples, rate = wav
    level = np.abs(samples.astype(np.int32))
    loud = np.flatnonzero(level > max(330, 0.04 * int(level.max())))
    if not len(loud):
        return audio
    start = max(0, int(loud[0]) - int(lead_s * rate))
    end = min(len(samples), int(loud[-1]) + 1 + int(tail_s * rate))
    return _pcm_to_wav(samples[start:end].tobytes(), sample_rate=rate)


class SpeechSynthesizer(Protocol):
    """What TTSWorker needs from an engine — GeminiTTS or VoxCPMTTS."""

    def synthesize(self, text: str) -> tuple[bytes, str]: ...


def synthesize_say(text: str, voice: Optional[str] = None) -> bytes:
    """Offline macOS `say` synthesis. Returns AIFF bytes.

    Shared by every engine as the last-resort fallback so the demo never goes
    mute when a network call or a model load fails.
    """
    if voice is None:
        voice = _SAY_VOICE if _THAI.search(text) else _SAY_VOICE_EN
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as f:
        path = f.name
    try:
        subprocess.run(
            ["say", "-v", voice, "-o", path, text],
            check=True,
            capture_output=True,
        )
        return Path(path).read_bytes()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


class GeminiTTS:
    """Synthesize Thai speech. Returns (audio_bytes, file_suffix)."""

    def __init__(self, api_key: Optional[str] = None, voice: str = _GEMINI_VOICE):
        self.voice = voice
        self._api_key = api_key or os.getenv("google_ai_studio_api_key")
        self._client = None
        if self._api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self._api_key)
            except Exception as e:  # pragma: no cover - env dependent
                print(f"[tts] Gemini client init failed; using macOS say: {e}")
                self._client = None

    @property
    def cache_id(self) -> str:
        """Identity of the voice this object produces, for the cue disk cache."""
        if self._client is None:
            return f"say:{_SAY_VOICE}"
        return f"gemini:{_GEMINI_TTS_MODEL}:{self.voice}"

    def synthesize(self, text: str) -> tuple[bytes, str]:
        if self._client is not None:
            try:
                return self._synthesize_gemini(text), ".wav"
            except Exception as e:
                print(f"[tts] Gemini synth failed ({e}); falling back to say")
        return self._synthesize_say(text), ".aiff"

    def _synthesize_gemini(self, text: str) -> bytes:
        assert (
            self._client is not None
        )  # only called from synthesize() when client is set
        from google.genai import types

        resp = self._client.models.generate_content(
            model=_GEMINI_TTS_MODEL,
            contents=text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=self.voice
                        )
                    )
                ),
            ),
        )
        pcm = resp.candidates[0].content.parts[0].inline_data.data
        assert isinstance(pcm, bytes), (
            f"Gemini TTS: expected bytes PCM, got {type(pcm)}"
        )
        return _pcm_to_wav(pcm)

    def _synthesize_say(self, text: str) -> bytes:
        return synthesize_say(text)


def cue_cache_stem(tts, text: str) -> str:
    """Filename stem (no suffix) for one (synthesizer, phrase) pair."""
    ident = getattr(tts, "cache_id", None) or type(tts).__name__
    return hashlib.sha1(f"{ident}\x00{text}".encode("utf-8")).hexdigest()


class TTSWorker:
    """Background audio player.

    - Cue channel: FIFO queue of pre-synthesized (bytes, suffix) clips. Never
      dropped; checked before feedback so cues win at scheduling boundaries.
    - Feedback channel: a single pending text (drop-stale, like LLMWorker).
      Synthesized in the worker thread and played only when no cue is queued,
      and only if it ends before its `finish_by` time.
    One clip plays at a time (afplay is blocking in the worker), so audio never
    overlaps.
    """

    def __init__(self, tts: SpeechSynthesizer, on_clip=None, player=None, on_play=None):
        """Hooks (all optional, all called on whichever thread synthesizes/plays):

        - `on_clip(audio, suffix, kind, text, key)` fires for every synthesized
          clip (kind is "cue" or "coach"; `key` is the cue key, None for coach) —
          the engine archives replayable MP3s from it.
        - `player(audio, suffix)` replaces the default afplay call; injected by
          tests so the suite stays silent.
        - `on_play(kind, text, key, started)` fires right before (True) and right
          after (False) each playback — the only place that knows *when* a cue
          is actually spoken, since cues are synthesized long before they play.
        """
        self._tts = tts
        self._on_clip = on_clip
        self._player = player or self._afplay
        self._on_play = on_play
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        # key -> (audio, suffix, text)
        self._cue_cache: dict[str, tuple[bytes, str, str]] = {}
        # (key, audio, suffix, text, latest monotonic start or None)
        self._cue_queue: list[tuple[str, bytes, str, str, Optional[float]]] = []
        self._pending_feedback_text: Optional[str] = None
        self._pending_finish_by: Optional[float] = None
        self._generation = 0  # bumped by clear(): older clips are not played
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def precache(
        self, phrases: dict[str, str], cache_dir: Optional[Path | str] = None
    ) -> int:
        """Load (or synthesize) the fixed cue phrases once, blocking. Call at
        startup, before `start()`.

        With `cache_dir`, every clip is persisted as
        `<cache_dir>/<sha1(cache_id + text)><suffix>` and reused on the next
        launch, so the on-device TTS only pays its ~1-2 s per phrase the first
        time a (voice, phrase) pair is ever seen. The cache key comes from the
        synthesizer's `cache_id` (model, voice clip, timesteps, …) so promoting
        a new `voices/coach.wav` or changing engines invalidates it naturally;
        a synthesizer without `cache_id` is keyed on its class name.

        Returns the number of phrases that came from the disk cache."""
        assert not self._running, "precache() must be called before start()"
        cache = Path(cache_dir) if cache_dir is not None else None
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
        hits = 0
        for key, text in phrases.items():
            audio = suffix = None
            stem = cache / cue_cache_stem(self._tts, text) if cache else None
            if stem is not None:
                for candidate in stem.parent.glob(stem.name + ".*"):
                    try:
                        audio, suffix = candidate.read_bytes(), candidate.suffix
                    except OSError:
                        audio = suffix = None
                    if audio:
                        hits += 1
                        break
            if audio is None or suffix is None:
                audio, suffix = self._tts.synthesize(text)
                if stem is not None:
                    try:
                        stem.with_suffix(suffix).write_bytes(audio)
                    except OSError as e:  # cache is best-effort
                        print(f"[tts] cue cache write failed: {e}")
            audio = trim_silence(audio)  # the disk cache keeps the raw clip
            self._cue_cache[key] = (audio, suffix, text)
            if self._on_clip is not None:
                self._on_clip(audio, suffix, "cue", text, key)
        return hits

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def play_cue(self, key: str, max_delay_s: Optional[float] = None) -> None:
        """Queue a cue. With `max_delay_s`, it is skipped if it could not start
        in time (a countdown number is wrong once its second has passed)."""
        with self._cv:
            clip = self._cue_cache.get(key)
            if clip is not None:
                start_by = (
                    None if max_delay_s is None else time.monotonic() + max_delay_s
                )
                self._cue_queue.append((key, clip[0], clip[1], clip[2], start_by))
                self._cv.notify()

    def submit_feedback(self, text: str, finish_by: Optional[float] = None) -> None:
        """Speak a coaching line. With `finish_by` (monotonic), a line that
        would still be playing at that time is dropped, so it never delays the
        next cue."""
        if not text:
            return
        with self._cv:
            self._pending_feedback_text = text  # newer overwrites older
            self._pending_finish_by = finish_by
            self._cv.notify()

    def clear(self) -> None:
        """Drop everything not playing yet, including a line being synthesized."""
        with self._cv:
            self._generation += 1
            self._cue_queue.clear()
            self._pending_feedback_text = None

    def _feedback_audio(self, text: str) -> tuple[bytes, str]:
        for audio, suffix, cached in self._cue_cache.values():
            if cached == text:  # a standard line: no synthesis wait
                return audio, suffix
        audio, suffix = self._tts.synthesize(text)
        return trim_silence(audio), suffix

    def stop(self) -> None:
        with self._cv:
            self._running = False
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while self._running:
            kind = None
            clip = None
            text = None
            finish_by = None
            with self._cv:
                while (
                    self._running
                    and not self._cue_queue
                    and (self._pending_feedback_text is None)
                ):
                    self._cv.wait(timeout=0.1)
                if not self._running:
                    return
                generation = self._generation
                if self._cue_queue:
                    kind, clip = "cue", self._cue_queue.pop(0)
                elif self._pending_feedback_text is not None:
                    kind, text = "feedback", self._pending_feedback_text
                    self._pending_feedback_text = None
                    finish_by = self._pending_finish_by
            if kind == "cue":
                assert clip is not None
                key, audio, suffix, cue_text, start_by = clip
                if start_by is not None and time.monotonic() > start_by:
                    continue
                self._play(audio, suffix, "cue", cue_text, key)
            elif kind == "feedback":
                assert text is not None
                try:
                    audio, suffix = self._feedback_audio(text)
                except Exception as e:
                    print(f"[tts] feedback synth failed: {e}")
                    continue
                if (
                    finish_by is not None
                    and time.monotonic() + clip_seconds(audio) > finish_by
                ):
                    continue
                if generation != self._generation:
                    continue
                if self._on_clip is not None:
                    self._on_clip(audio, suffix, "coach", text, None)
                # A cue may have arrived during synthesis — it wins; drop this.
                with self._lock:
                    skip = bool(self._cue_queue) or generation != self._generation
                if not skip:
                    self._play(audio, suffix, "coach", text, None)

    def _play(
        self, audio: bytes, suffix: str, kind: str, text: str, key: Optional[str]
    ) -> None:
        if self._on_play is not None:
            self._on_play(kind, text, key, True)
        try:
            self._player(audio, suffix)
        finally:
            if self._on_play is not None:
                self._on_play(kind, text, key, False)

    @staticmethod
    def _afplay(audio: bytes, suffix: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio)
            path = f.name
        try:
            subprocess.run(["afplay", path], check=False)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
