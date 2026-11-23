"""Prepare a TTS clip for playback on the phone (downlink binary type 0x02).

VoxCPM2 and Gemini synthesize WAV, which Android plays natively; the macOS
`say` fallback produces AIFF, which Android cannot — it is converted with
`afconvert` (always present on macOS). Anything else returns None and the Mac
keeps playing that clip itself.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Optional

from mobile.protocol import AUDIO_FORMAT_WAV


def _wav_ms(data: bytes) -> Optional[int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate = w.getframerate()
            return round(w.getnframes() * 1000 / rate) if rate > 0 else None
    except (wave.Error, EOFError):
        return None


def _aiff_to_wav(data: bytes) -> Optional[bytes]:
    tool = shutil.which("afconvert")
    if tool is None:
        return None
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.aiff", Path(d) / "out.wav"
        src.write_bytes(data)
        r = subprocess.run(
            [tool, "-f", "WAVE", "-d", "LEI16", str(src), str(dst)],
            capture_output=True,
            timeout=10,
        )
        if r.returncode != 0 or not dst.exists():
            return None
        return dst.read_bytes()


def phone_clip(audio: bytes, suffix: str) -> Optional[tuple[bytes, int, int]]:
    """(clip bytes, AUDIO_FORMAT_*, duration_ms) the phone can play, or None."""
    if not audio:
        return None
    suffix = suffix.lower()
    if suffix in (".aiff", ".aif"):
        converted = _aiff_to_wav(audio)
        if converted is None:
            return None
        audio, suffix = converted, ".wav"
    if suffix != ".wav":
        return None
    ms = _wav_ms(audio)
    if ms is None:
        return None
    return audio, AUDIO_FORMAT_WAV, ms
