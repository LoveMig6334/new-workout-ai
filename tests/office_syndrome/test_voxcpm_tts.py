"""VoxCPMTTS unit tests — no model weights required (the engine is faked)."""

import io
import wave

import numpy as np
import pytest


class _FakeSeg:
    def __init__(self, audio, sample_rate=48000):
        self.audio = audio
        self.sample_rate = sample_rate


class _FakeModel:
    """Records generate() kwargs and returns two streamed segments."""

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        yield _FakeSeg(np.zeros(480, dtype=np.float32))
        yield _FakeSeg(np.full(480, 0.5, dtype=np.float32))


def _make_tts(monkeypatch, **kwargs):
    """Build a VoxCPMTTS with model loading stubbed out."""
    from feedback import voxcpm_tts as mod

    tts = mod.VoxCPMTTS.__new__(mod.VoxCPMTTS)  # bypass __init__/model load
    import threading

    tts._lock = threading.Lock()
    tts._model = kwargs.get("model", _FakeModel())
    tts.voice_wav = kwargs.get("voice_wav")
    tts.timesteps = kwargs.get("timesteps", 10)
    tts.cfg_value = kwargs.get("cfg_value", 2.0)
    return tts


def test_synthesize_returns_playable_wav(monkeypatch):
    tts = _make_tts(monkeypatch)
    audio, suffix = tts.synthesize("ทดสอบ")

    assert suffix == ".wav"
    with wave.open(io.BytesIO(audio), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        # both streamed segments are concatenated, not just the last one
        assert wf.getnframes() == 960


def test_generate_receives_voice_and_tuning_params(monkeypatch):
    model = _FakeModel()
    tts = _make_tts(
        monkeypatch,
        model=model,
        voice_wav="voices/coach.wav",
        timesteps=7,
        cfg_value=3.0,
    )
    tts.synthesize("ทดสอบ")

    (call,) = model.calls
    assert call["ref_audio"] == "voices/coach.wav"
    assert call["inference_timesteps"] == 7
    assert call["cfg_value"] == 3.0
    assert call["text"] == "ทดสอบ"


def test_falls_back_to_say_when_model_missing(monkeypatch):
    from feedback import voxcpm_tts as mod

    tts = _make_tts(monkeypatch, model=None)
    monkeypatch.setattr(mod, "synthesize_say", lambda text: b"AIFFDATA")

    assert tts.synthesize("ทดสอบ") == (b"AIFFDATA", ".aiff")


def test_falls_back_to_say_when_generate_raises(monkeypatch):
    from feedback import voxcpm_tts as mod

    class _Boom:
        def generate(self, **kwargs):
            raise RuntimeError("mlx exploded")

    tts = _make_tts(monkeypatch, model=_Boom())
    monkeypatch.setattr(mod, "synthesize_say", lambda text: b"AIFFDATA")

    assert tts.synthesize("ทดสอบ") == (b"AIFFDATA", ".aiff")


def test_empty_output_falls_back(monkeypatch):
    from feedback import voxcpm_tts as mod

    class _Silent:
        def generate(self, **kwargs):
            return iter(())

    tts = _make_tts(monkeypatch, model=_Silent())
    monkeypatch.setattr(mod, "synthesize_say", lambda text: b"AIFFDATA")

    assert tts.synthesize("ทดสอบ") == (b"AIFFDATA", ".aiff")


def test_worker_accepts_voxcpm_engine(monkeypatch):
    """TTSWorker is engine-agnostic — it only needs synthesize()."""
    from feedback.tts import TTSWorker

    tts = _make_tts(monkeypatch)
    worker = TTSWorker(tts)
    worker.precache({"start": "เริ่ม"})

    assert "start" in worker._cue_cache
    assert worker._cue_cache["start"][1] == ".wav"


@pytest.mark.parametrize("bad", [-2.0, 2.0])
def test_audio_is_clipped_to_int16_range(monkeypatch, bad):
    class _Loud:
        def generate(self, **kwargs):
            yield _FakeSeg(np.full(16, bad, dtype=np.float32))

    tts = _make_tts(monkeypatch, model=_Loud())
    audio, _ = tts.synthesize("ทดสอบ")
    with wave.open(io.BytesIO(audio), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert samples.min() >= -32767 and samples.max() <= 32767
