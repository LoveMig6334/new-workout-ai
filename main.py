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


def build_command(argv: list[str]) -> list[str]:
    return [sys.executable, "-m", "streamlit", "run", str(APP_PATH), *argv]


def main() -> int:
    return subprocess.call(build_command(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
