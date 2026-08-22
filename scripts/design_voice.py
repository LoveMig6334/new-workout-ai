"""Audition energetic Thai coach voices via VoxCPM2 voice design.

Voice design re-samples a *new* voice on every call, so it cannot be used
directly at runtime — the coach would change voice between sets. Instead this
script auditions candidate descriptions, writes each to a .wav, and you pick
one. The chosen clip then becomes the fixed reference for cloning in
`feedback/voxcpm_tts.py`, which keeps the voice identical across the routine.

    uv run python scripts/design_voice.py                  # audition all candidates
    uv run python scripts/design_voice.py --takes 3        # 3 variations each
    uv run python scripts/design_voice.py --only bright_female_coach

Then listen (afplay voices/auditions/*.wav) and promote the winner:

    uv run python scripts/design_voice.py --promote bright_female_coach_take2
"""

from __future__ import annotations

import argparse
import shutil
import wave
from pathlib import Path

import numpy as np

VOICES_DIR = Path("voices")
AUDITION_DIR = VOICES_DIR / "auditions"

# The line used for auditions — a real cue, long enough to judge energy.
AUDITION_TEXT = "ตรงหน้าวันทยาหัตถ์ ยกอกอึบ! ทำความเคารพประทาณในพิธี"

# Voice-design descriptions, structured the way VoxCPM2 responds best:
# identity -> texture -> delivery/energy.
CANDIDATES: dict[str, str] = {
    "bright_female_coach": (
        "a young Thai female fitness instructor, bright and clear voice, "
        "speaking with high energy and encouragement, upbeat and motivating"
    ),
    "warm_female_coach": (
        "a friendly Thai female wellness coach in her thirties, warm and "
        "smooth voice, speaking cheerfully with lively encouraging energy"
    ),
    "energetic_male_coach": (
        "a Thai male personal trainer in his thirties, strong clear voice, "
        "speaking with punchy motivating energy like cheering someone on"
    ),
    "calm_female_guide": (
        "a Thai female yoga instructor, gentle warm voice, speaking calmly "
        "and positively with steady reassuring encouragement"
    ),
    "announcer_male": (
        "a Thai male sports announcer, deep resonant voice, delivering lines "
        "with rhythmic intensity and enthusiastic drive"
    ),
}


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write float32 [-1, 1] mono audio as 16-bit PCM WAV."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def synth(model, text: str, instruct: str | None, timesteps: int):
    """Run generate() and concatenate all streamed segments."""
    chunks, sr = [], 48000
    for seg in model.generate(
        text=text, instruct=instruct, inference_timesteps=timesteps, cfg_value=2.0
    ):
        chunks.append(np.asarray(seg.audio, dtype=np.float32))
        sr = int(seg.sample_rate)
    return np.concatenate(chunks), sr


def promote(name: str) -> None:
    """Copy an audition clip to voices/<coach>.wav + its transcript."""
    src = AUDITION_DIR / f"{name}.wav"
    if not src.exists():
        raise SystemExit(f"no such audition: {src}")
    dst = VOICES_DIR / "coach.wav"
    shutil.copy(src, dst)
    (VOICES_DIR / "coach.txt").write_text(AUDITION_TEXT, encoding="utf-8")
    print(f"promoted {src} -> {dst}")
    print(f"transcript -> {VOICES_DIR / 'coach.txt'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/voxcpm2/8bit")
    ap.add_argument("--takes", type=int, default=2, help="variations per candidate")
    ap.add_argument("--timesteps", type=int, default=10)
    ap.add_argument("--only", help="audition a single candidate by name")
    ap.add_argument("--promote", help="promote an audition clip to the coach voice")
    args = ap.parse_args()

    if args.promote:
        promote(args.promote)
        return

    names = [args.only] if args.only else list(CANDIDATES)
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        raise SystemExit(f"unknown candidate(s): {unknown}\nknown: {list(CANDIDATES)}")

    from mlx_audio.tts.utils import load_model

    model = load_model(args.model)
    AUDITION_DIR.mkdir(parents=True, exist_ok=True)

    for name in names:
        for take in range(1, args.takes + 1):
            audio, sr = synth(model, AUDITION_TEXT, CANDIDATES[name], args.timesteps)
            out = AUDITION_DIR / f"{name}_take{take}.wav"
            write_wav(out, audio, sr)
            print(f"{out}  ({len(audio) / sr:.1f}s)")

    print(f"\nListen:  afplay {AUDITION_DIR}/<name>.wav")
    print(
        "Promote: uv run python scripts/design_voice.py --promote <name-without-.wav>"
    )


if __name__ == "__main__":
    main()
