"""Launch the Workout AI dashboard.

    uv run python main.py                       # default port
    uv run python main.py --server.port 8600    # extra args go to streamlit

Equivalent to `uv run streamlit run src/webui/app.py`, plus: the Thai coach's
LLM endpoint (`local-mtp 9b`, Qwen3.5-9B on port 8001) is started first so its
weights load while Streamlit and the pose / TTS stages come up. The command is
idempotent (a running model is left alone), and `PipelineEngine` waits for the
endpoint to answer before it reports the LLM stage ready, so this is only a
head start — `feedback.llm.ensure_server` is the guarantee.
"""

from __future__ import annotations

import os
import shutil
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

DEFAULT_LLM_MODEL_KEY = "9b"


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


def _truthy(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def find_local_mtp(env: dict | None = None) -> str | None:
    """`local-mtp` script: WORKOUT_LOCAL_MTP, then PATH, then ~/.local/bin."""
    env = os.environ if env is None else env
    explicit = env.get("WORKOUT_LOCAL_MTP")
    if explicit:
        return explicit if Path(explicit).exists() else None
    found = shutil.which("local-mtp", path=env.get("PATH"))
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "local-mtp"
    return str(fallback) if fallback.exists() else None


def llm_start_command(env: dict | None = None) -> list[str] | None:
    """The `local-mtp start <key>` invocation, or None when it must not run:
    autostart disabled (WORKOUT_LLM_AUTOSTART=0), the dashboard is rehearsing
    against FakeEngine (WORKOUT_UI_ENGINE=fake), or the script is missing."""
    env = os.environ if env is None else env
    if not _truthy(env.get("WORKOUT_LLM_AUTOSTART"), True):
        return None
    if env.get("WORKOUT_UI_ENGINE", "").strip().lower() == "fake":
        return None
    script = find_local_mtp(env)
    if script is None:
        return None
    return [script, "start", env.get("WORKOUT_LLM_MODEL_KEY") or DEFAULT_LLM_MODEL_KEY]


def start_llm_endpoint(run=subprocess.run, env: dict | None = None) -> bool:
    """Kick off the local-mtp endpoint (non-blocking: local-mtp itself returns
    right after spawning the server). Never fatal — the engine's LLM load step
    surfaces a proper hint if the endpoint is still missing later."""
    cmd = llm_start_command(env)
    if cmd is None:
        return False
    # `uv run` exported this project's VIRTUAL_ENV; local-mtp runs `uv run` in
    # its own checkout and warns about the mismatch, so drop it for the child.
    child_env = dict(os.environ if env is None else env)
    child_env.pop("VIRTUAL_ENV", None)
    try:
        proc = run(cmd, capture_output=True, text=True, env=child_env, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[main] could not run {' '.join(cmd)}: {e}", file=sys.stderr)
        return False
    out = (proc.stdout or "").strip()
    if out:
        print(out)
    if proc.returncode != 0:
        print(
            f"[main] `{' '.join(cmd)}` exited {proc.returncode}: "
            f"{(proc.stderr or '').strip()}",
            file=sys.stderr,
        )
        return False
    return True


def main() -> int:
    start_llm_endpoint()
    return subprocess.call(build_command(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
