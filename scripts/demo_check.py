"""Pre-demo preflight. Run this before walking on stage.

    uv run python scripts/demo_check.py

Exits non-zero if any required asset is missing, and prints exactly what to run
to fix it.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_REQUIRED_PACKAGES = ("streamlit", "plotly", "cv2", "onnxruntime", "mlx")


def _packages() -> tuple[bool, str]:
    missing = [p for p in _REQUIRED_PACKAGES if importlib.util.find_spec(p) is None]
    if missing:
        return False, f"missing {', '.join(missing)} — run `uv sync --all-extras`"
    return True, ""


def _path_check(rel: str, hint: str) -> tuple[bool, str]:
    return (ROOT / rel).exists(), hint


def _llm_endpoint_check() -> tuple[bool, str]:
    """The Thai coach is the machine-local `local-mtp` Qwen endpoint. Pass when
    it already answers, or when `local-mtp` is available so the launcher /
    engine can start it (`feedback.llm.ensure_server`)."""
    sys.path.insert(0, str(ROOT / "src"))
    from feedback import llm

    if llm.server_healthy():
        return True, ""
    if llm.find_local_mtp() is not None:
        return True, ""
    return (
        False,
        "install the local_mtp_agent checkout and put `local-mtp` on PATH "
        "(or set WORKOUT_LOCAL_MTP), then `local-mtp 9b`",
    )


def preflight() -> list[tuple[str, bool, str]]:
    ok_pkgs, pkg_hint = _packages()
    rows = [("python packages", ok_pkgs, pkg_hint)]
    rows.append(
        (
            "pose weights",
            *_path_check(
                "models/rtmlib_cache",
                "run `uv run python scripts/download_models.py`",
            ),
        )
    )
    rows.append(("llm endpoint", *_llm_endpoint_check()))
    rows.append(
        (
            "tts weights",
            *_path_check(
                "models/voxcpm2/8bit",
                "run `uv run python scripts/download_models.py`, or "
                "`hf download mlx-community/VoxCPM2-8bit --local-dir "
                "models/voxcpm2/8bit`, or use the gemini voice",
            ),
        )
    )
    rows.append(
        (
            "coach voice",
            *_path_check(
                "voices/coach.wav",
                "run `uv run python scripts/design_voice.py --promote <take>`",
            ),
        )
    )
    rows.append(
        (
            "3d rig (optional)",
            *_path_check(
                "vendor/motionbert",
                "optional — re-clone MotionBERT for the 3D panel",
            ),
        )
    )
    rows.append(
        (
            "ffmpeg",
            shutil.which("ffmpeg") is not None
            or importlib.util.find_spec("imageio_ffmpeg") is not None,
            "install ffmpeg or `uv add imageio-ffmpeg` (clips fall back to WAV)",
        )
    )
    return rows


def format_rows(rows) -> str:
    lines = []
    for name, ok, hint in rows:
        mark = "✅" if ok else "❌"
        lines.append(f"{mark}  {name}" + (f"\n     → {hint}" if not ok else ""))
    return "\n".join(lines)


REQUIRED = {"python packages", "pose weights", "llm endpoint"}


def main() -> int:
    rows = preflight()
    print(format_rows(rows))
    failed = [name for name, ok, _ in rows if not ok and name in REQUIRED]
    if failed:
        print(f"\nBLOCKING: {', '.join(failed)}")
        return 1
    print("\nReady to demo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
