"""On-device Thai TTS via VoxCPM2 (MLX, Apple Silicon).

Drop-in replacement for `GeminiTTS`: same `synthesize(text) -> (bytes, suffix)`
contract, so `TTSWorker` takes either without changes. Runs fully offline — no
API key, no network — at roughly 2.5x realtime on an M5 Max at the default 10
inference timesteps (see `docs/perf/` and `scripts/bench_voxcpm.py`).

Voice stability is the reason this wraps cloning rather than voice design:
VoxCPM2 re-samples a *new* voice on every voice-design call, so the coach would
change identity between sets. Instead a single designed clip is frozen to
`voices/coach.wav` (see `scripts/design_voice.py`) and every utterance clones
from it. With no clip present the model's own zero-shot voice is used, which is
consistent within a process but not across restarts.

Falls back to macOS `say` if the model cannot load or a generation fails, so the
demo never goes mute.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np

from feedback.tts import _pcm_to_wav, synthesize_say

_DEFAULT_MODEL_DIR = "models/voxcpm2/8bit"
_DEFAULT_VOICE_WAV = "voices/coach.wav"

# 10 is the model default (best quality); 7 and 5 trade prosody for latency.
_DEFAULT_TIMESTEPS = 10
_DEFAULT_CFG = 2.0


class VoxCPMTTS:
    """Synthesize Thai speech on-device. Returns (audio_bytes, file_suffix)."""

    def __init__(
        self,
        model_path: str = _DEFAULT_MODEL_DIR,
        voice_wav: Optional[str] = _DEFAULT_VOICE_WAV,
        timesteps: int = _DEFAULT_TIMESTEPS,
        cfg_value: float = _DEFAULT_CFG,
    ):
        self.timesteps = timesteps
        self.cfg_value = cfg_value
        self.model_path = model_path
        # MLX models are not reentrant; TTSWorker synthesizes on its own thread
        # while precache() runs on the main thread, so serialize generation.
        self._lock = threading.Lock()
        self._model = None

        wav = Path(voice_wav) if voice_wav else None
        self.voice_wav = str(wav) if wav and wav.exists() else None
        if voice_wav and self.voice_wav is None:
            print(
                f"[tts] no reference voice at {voice_wav}; using VoxCPM2 zero-shot "
                "voice (run scripts/design_voice.py to pick a coach voice)"
            )

        try:
            from mlx_audio.tts.utils import load_model

            self._model = load_model(model_path)
        except Exception as e:  # pragma: no cover - env dependent
            print(f"[tts] VoxCPM2 load failed; using macOS say: {e}")
            self._model = None

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def cache_id(self) -> str:
        """Identity of the voice this object produces, for the cue disk cache.
        Includes the reference clip's size + mtime so a re-promoted
        `voices/coach.wav` invalidates the cached cues."""
        if self._model is None:
            return "say"
        voice = "zero-shot"
        if self.voice_wav:
            st = Path(self.voice_wav).stat()
            voice = f"{self.voice_wav}:{st.st_size}:{int(st.st_mtime)}"
        return f"voxcpm2:{self.model_path}:{voice}:{self.timesteps}:{self.cfg_value}"

    def warmup(self) -> None:
        """Pay the one-off MLX kernel-compilation cost (~2s) before the loop."""
        if self._model is None:
            return
        try:
            self.synthesize("เริ่ม")
        except Exception as e:  # pragma: no cover - env dependent
            print(f"[tts] VoxCPM2 warmup failed: {e}")

    def synthesize(self, text: str) -> tuple[bytes, str]:
        if self._model is not None:
            try:
                return self._synthesize_voxcpm(text), ".wav"
            except Exception as e:
                print(f"[tts] VoxCPM2 synth failed ({e}); falling back to say")
        return synthesize_say(text), ".aiff"

    def _synthesize_voxcpm(self, text: str) -> bytes:
        assert self._model is not None  # only called when the model loaded
        chunks: list[np.ndarray] = []
        sample_rate = 48000
        with self._lock:
            for seg in self._model.generate(
                text=text,
                ref_audio=self.voice_wav,
                inference_timesteps=self.timesteps,
                cfg_value=self.cfg_value,
            ):
                chunks.append(np.asarray(seg.audio, dtype=np.float32))
                sample_rate = int(seg.sample_rate)
        if not chunks:
            raise RuntimeError("VoxCPM2 produced no audio")
        audio = np.concatenate(chunks)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        return _pcm_to_wav(pcm.tobytes(), sample_rate=sample_rate)
