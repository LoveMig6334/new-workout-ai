"""Server-side prep of TTS clips for phone playback (pure-ish; afconvert only
for the macOS `say` AIFF fallback)."""

import io
import shutil
import subprocess
import wave

import pytest

from mobile.audio import phone_clip
from mobile.protocol import AUDIO_FORMAT_WAV


def _wav(seconds, rate=22050):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def test_wav_passes_through_with_its_duration():
    clip = _wav(1.25)
    data, fmt, ms = phone_clip(clip, ".wav")
    assert data == clip and fmt == AUDIO_FORMAT_WAV and ms == 1250


@pytest.mark.parametrize(
    "audio,suffix", [(b"garbage", ".wav"), (b"", ".wav"), (b"x", ".ogg")]
)
def test_unplayable_input_returns_none(audio, suffix):
    assert phone_clip(audio, suffix) is None


@pytest.mark.skipif(shutil.which("afconvert") is None, reason="macOS afconvert only")
def test_aiff_from_say_is_converted_to_wav(tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(_wav(0.5))
    aiff = tmp_path / "a.aiff"
    subprocess.run(
        ["afconvert", "-f", "AIFF", "-d", "BEI16", str(src), str(aiff)], check=True
    )
    out = phone_clip(aiff.read_bytes(), ".aiff")
    assert out is not None
    data, fmt, ms = out
    assert fmt == AUDIO_FORMAT_WAV and data[:4] == b"RIFF" and abs(ms - 500) <= 5
