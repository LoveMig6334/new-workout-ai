"""Launch the Workout AI dashboard.

    uv run python main.py                       # default port
    uv run python main.py --server.port 8600    # extra args go to streamlit

Equivalent to `uv run streamlit run src/webui/app.py`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent / "src" / "webui" / "app.py"

# Streamlit's default runs a full `gc.collect(2)` after EVERY script and fragment
# run. With seven `run_every` fragments (~9 reruns/s) and ~8 GB of model objects
# in the process, each collection holds the GIL ~70-110 ms and starves the engine
# thread (29 -> 12 camera fps, RTMPose 20 -> 46 ms). `.streamlit/config.toml`
# turns it off when `streamlit run` is invoked from the repo root; this flag makes
# the launcher independent of the cwd. User argv comes last so it still wins.
# Measured in docs/perf/2026-08-30-streamlit-gc-stall.md.
_RUNTIME_FLAGS = ["--runner.postScriptGC", "false"]


def build_command(argv: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        *_RUNTIME_FLAGS,
        *argv,
    ]


def main() -> int:
    return subprocess.call(build_command(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
