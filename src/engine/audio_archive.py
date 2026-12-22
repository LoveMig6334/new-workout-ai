"""Archive every synthesized utterance as a replayable file.

The demo speaks through the laptop's speakers (TTSWorker -> afplay); this module
additionally persists each clip so the dashboard can list and replay them, and
so a run can be debugged after the fact. MP3 is preferred (small, plays
everywhere); if no ffmpeg is reachable the original WAV/AIFF is kept — st.audio
plays those too, so the replay list never disappears.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class AudioClip:
    clip_id: str
    kind: str  # cue | coach | summary
    text: str
    path: str  # file name relative to the session's audio dir (see resolve())
    ts: float  # monotonic timestamp of synthesis (not playback)
    duration_s: float
    fmt: str  # mp3 | wav | aiff

    def resolve(self, audio_dir: Path | str) -> Path:
        """Absolute location of the file. `path` is stored relative so a
        `runs/<session>/` folder can be moved or zipped; consumers must join."""
        return Path(audio_dir) / self.path

    def to_dict(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "kind": self.kind,
            "text": self.text,
            "path": self.path,
            "ts": self.ts,
            "duration_s": self.duration_s,
            "fmt": self.fmt,
        }


def ffmpeg_exe() -> Optional[str]:
    """PATH ffmpeg first (fastest, usually a real build), then the wheel-bundled
    static binary from imageio-ffmpeg. None if neither is available."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def encode_mp3(src: Path, dst: Path, bitrate: str = "96k") -> bool:
    """Transcode `src` to MP3 at `dst`. Returns False if no encoder is available
    or ffmpeg failed — the caller then keeps the original format."""
    exe = ffmpeg_exe()
    if exe is None:
        return False
    try:
        subprocess.run(
            [
                exe,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-b:a",
                bitrate,
                str(dst),
            ],
            check=True,
            capture_output=True,
        )
    except Exception:
        return False
    return dst.exists() and dst.stat().st_size > 0


def _wav_duration_s(audio: bytes) -> float:
    """Duration from a WAV header; 0.0 for anything else (AIFF, mp3)."""
    with contextlib.suppress(Exception):
        with wave.open(io.BytesIO(audio), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())
    return 0.0


def _slug(kind: str, text: str, limit: int = 24) -> str:
    """ASCII-only file stem tail. Thai combining marks are not `isalnum()`, so a
    Thai phrase would be mangled into underscores; instead keep only ASCII
    alphanumerics, collapse everything else to a single `_`, and fall back to
    the bare kind (-> `NNNN_coach.mp3`) when nothing survives."""
    out: list[str] = []
    for c in text.strip():
        if c.isascii() and c.isalnum():
            out.append(c)
        elif out and out[-1] != "_":
            out.append("_")
    tail = "".join(out)[:limit].strip("_")
    return f"{kind}_{tail}" if tail else kind


class AudioArchive:
    """Sequentially-numbered clip store for one session. Thread-safe: the TTS
    worker thread calls save() while the UI thread reads clips()."""

    def __init__(
        self,
        audio_dir: Path | str,
        encoder: Callable[[Path, Path, str], bool] = encode_mp3,
    ):
        self.audio_dir = Path(audio_dir)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self._encoder = encoder
        self._lock = threading.Lock()
        self._clips: list[AudioClip] = []
        self._counter = 0

    def save(
        self,
        audio: bytes,
        suffix: str,
        kind: str,
        text: str,
        ts: float,
        slug: Optional[str] = None,
    ) -> AudioClip:
        """`slug` (e.g. the cue key `count_3`) overrides the text-derived slug,
        giving stable names like `0001_cue_count_3.mp3`."""
        with self._lock:
            self._counter += 1
            clip_id = f"{self._counter:04d}"

        tail = _slug(kind, slug) if slug else _slug(kind, text)
        stem = f"{clip_id}_{tail}"
        src_path = self.audio_dir / f"{stem}{suffix}"
        src_path.write_bytes(audio)

        mp3_path = self.audio_dir / f"{stem}.mp3"
        if suffix != ".mp3" and self._encoder(src_path, mp3_path, "96k"):
            src_path.unlink(missing_ok=True)
            final, fmt = mp3_path, "mp3"
        else:
            final, fmt = src_path, suffix.lstrip(".")

        clip = AudioClip(
            clip_id=clip_id,
            kind=kind,
            text=text,
            path=final.name,  # relative to self.audio_dir; see AudioClip.resolve
            ts=ts,
            duration_s=_wav_duration_s(audio),
            fmt=fmt,
        )
        with self._lock:
            self._clips.append(clip)
        return clip

    def clips(self) -> tuple[AudioClip, ...]:
        with self._lock:
            return tuple(self._clips)

    def for_new_session(self, audio_dir: Path | str) -> "AudioArchive":
        """An archive in `audio_dir` that starts with this one's cue clips: they
        are synthesized once per launch but belong to every session."""
        new = AudioArchive(audio_dir, self._encoder)
        with self._lock:
            cues = [c for c in self._clips if c.kind == "cue"]
            new._counter = self._counter
        for clip in cues:
            with contextlib.suppress(OSError):
                shutil.copyfile(
                    clip.resolve(self.audio_dir), clip.resolve(new.audio_dir)
                )
                new._clips.append(clip)
        return new

    def write_index(self) -> None:
        payload = [c.to_dict() for c in self.clips()]
        (self.audio_dir / "index.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def load_index(audio_dir: Path | str) -> tuple[AudioClip, ...]:
        path = Path(audio_dir) / "index.json"
        if not path.exists():
            return ()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return tuple(AudioClip(**item) for item in raw)
