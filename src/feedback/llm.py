"""Thai coaching LLM — a thin client for the machine-local `local-mtp` endpoint.

The coaching model is no longer loaded in-process. `local-mtp` (the
`local_mtp_agent` checkout, `~/.local/bin/local-mtp`) serves Qwen3.5-9B through
mtplx as an OpenAI-compatible HTTP server on port 8001, and `ThaiCoachLLM`
POSTs `/v1/chat/completions` to it. `ensure_server()` starts the endpoint with
`local-mtp start 9b` when it is not already answering and waits for weights to
load; `main.py` kicks the same command off early so the load overlaps the
dashboard's own startup.

Every request sends `enable_thinking: false`: the server runs with
`--reasoning auto`, and a thinking turn spends the whole `max_tokens` budget on
`reasoning_content` and returns an empty coaching phrase (measured: 160/160
reasoning tokens, `finish_reason=length`). With thinking off the live nudge
takes ~0.6 s and the set summary ~0.7 s on the 9B.

Environment overrides (all optional):
    WORKOUT_LLM_URL          base URL, default http://127.0.0.1:8001/v1
    WORKOUT_LLM_MODEL        served model id, default qwen3.5-9b-mtplx-speed
    WORKOUT_LLM_MODEL_KEY    `local-mtp` model key to start, default 9b
    WORKOUT_LLM_AUTOSTART    "0" to never run `local-mtp` (endpoint must be up)
    WORKOUT_LOCAL_MTP        path to the `local-mtp` script if it isn't on PATH
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
from feedback.languages import build_prompt, clean_reply, fallback_line, system_prompt

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_MODEL_ID = "qwen3.5-9b-mtplx-speed"
DEFAULT_MODEL_KEY = "9b"
DEFAULT_MODEL_LABEL = "Qwen3.5-9B · local-mtp :8001"
# Weights for the 9B load in a few seconds warm; leave headroom for a cold
# start next to the pose / TTS stages.
DEFAULT_START_TIMEOUT_S = 180.0
DEFAULT_REQUEST_TIMEOUT_S = 60.0

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)

Transport = Callable[[str, dict, float], dict]


class LLMServerError(RuntimeError):
    """The local-mtp endpoint could not be reached or started."""


def base_url() -> str:
    return os.environ.get("WORKOUT_LLM_URL", DEFAULT_BASE_URL).rstrip("/")


def model_id() -> str:
    return os.environ.get("WORKOUT_LLM_MODEL", DEFAULT_MODEL_ID)


def model_key() -> str:
    return os.environ.get("WORKOUT_LLM_MODEL_KEY", DEFAULT_MODEL_KEY)


def autostart_enabled() -> bool:
    return os.environ.get("WORKOUT_LLM_AUTOSTART", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def find_local_mtp() -> Optional[str]:
    """Locate the `local-mtp` script: env override, PATH, then ~/.local/bin."""
    explicit = os.environ.get("WORKOUT_LOCAL_MTP")
    if explicit:
        return explicit if Path(explicit).exists() else None
    found = shutil.which("local-mtp")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "local-mtp"
    return str(fallback) if fallback.exists() else None


def local_mtp_command(key: Optional[str] = None) -> list[str]:
    """`local-mtp start <key>` — idempotent: a running model is reported, not
    restarted. Raises LLMServerError when the script cannot be found."""
    script = find_local_mtp()
    if script is None:
        raise LLMServerError(
            "`local-mtp` not found — install the local_mtp_agent checkout "
            "(scripts/local-mtp symlinked into ~/.local/bin) or set "
            "WORKOUT_LOCAL_MTP to its path"
        )
    return [script, "start", key or model_key()]


def spawn_env() -> dict:
    """Environment for the `local-mtp` subprocess. `uv run` exports this
    project's VIRTUAL_ENV; local-mtp runs `uv run` inside *its* checkout, which
    warns about the mismatch, so drop it."""
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    return env


def server_healthy(url: Optional[str] = None, timeout: float = 3.0) -> bool:
    """True when GET /v1/models answers 200 (mtplx answers only once the weights
    are loaded, so this doubles as a readiness probe)."""
    try:
        with urllib.request.urlopen(
            f"{url or base_url()}/models", timeout=timeout
        ) as r:
            return r.status == 200
    except Exception:
        return False


def wait_healthy(
    url: Optional[str] = None,
    timeout: float = DEFAULT_START_TIMEOUT_S,
    poll_s: float = 1.0,
    healthy: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    probe = healthy or (lambda: server_healthy(url))
    deadline = time.monotonic() + timeout
    while True:
        if probe():
            return True
        if time.monotonic() >= deadline:
            return False
        sleep(poll_s)


def start_server(
    key: Optional[str] = None,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Run `local-mtp start <key>` (returns as soon as the server is spawned)
    and return its stdout. A non-zero exit (unknown model, or an exclusive
    model like the 125B `flash` already resident) raises LLMServerError with
    local-mtp's own message so the dashboard's load step can show it."""
    cmd = local_mtp_command(key)
    proc = run(cmd, capture_output=True, text=True, env=spawn_env(), timeout=120)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        # local-mtp's usage dump is noise; keep the lines that explain the refusal.
        reasons = [ln for ln in detail if ln.startswith("local-mtp:")] or detail[-2:]
        raise LLMServerError(
            f"`{' '.join(cmd)}` failed (exit {proc.returncode}): " + " ".join(reasons)
        )
    return proc.stdout


def ensure_server(
    url: Optional[str] = None,
    key: Optional[str] = None,
    timeout: float = DEFAULT_START_TIMEOUT_S,
    healthy: Callable[[], bool] | None = None,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Make sure the endpoint answers: probe it, start it via local-mtp if it
    doesn't, then wait for readiness. Returns a short status string."""
    url = (url or base_url()).rstrip("/")
    probe = healthy or (lambda: server_healthy(url))
    if probe():
        return "already running"
    start_server(key, run=run)
    if not wait_healthy(url, timeout=timeout, healthy=probe, sleep=sleep):
        raise LLMServerError(
            f"local-mtp endpoint {url} did not become healthy within {timeout:.0f}s "
            f"— check `local-mtp status` / `local-mtp logs {key or model_key()}`"
        )
    return "started"


def _http_post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise LLMServerError(f"endpoint returned HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise LLMServerError(f"endpoint unreachable at {url}: {e.reason}") from e


def _message_text(response: dict) -> str:
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMServerError(f"malformed completion: {response!r}"[:300]) from e
    content = message.get("content") or ""
    return _THINK_BLOCK.sub("", content).strip()


class ThaiCoachLLM:
    """Thai coaching text from the local-mtp Qwen endpoint. Text-only prompts;
    `frame_bgr` is accepted for interface compatibility and ignored."""

    def __init__(
        self,
        url: Optional[str] = None,
        model: Optional[str] = None,
        autostart: Optional[bool] = None,
        start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        transport: Optional[Transport] = None,
        label: str = DEFAULT_MODEL_LABEL,
    ):
        self.url = (url or base_url()).rstrip("/")
        self.model = model or model_id()
        self.label = label
        self._timeout = request_timeout_s
        self._post = transport or _http_post_json
        if autostart is None:
            autostart = autostart_enabled()
        if autostart:
            self.server_status = ensure_server(self.url, timeout=start_timeout_s)
        elif server_healthy(self.url):
            self.server_status = "already running"
        else:
            raise LLMServerError(
                f"local-mtp endpoint {self.url} is not answering and "
                "WORKOUT_LLM_AUTOSTART=0 — run `local-mtp 9b` first"
            )

    @staticmethod
    def build_messages(payload, exercise=None) -> list[dict]:
        if not isinstance(payload, (HoldAnalysis, LiveSnapshot)):
            raise TypeError(f"Unsupported payload type: {type(payload).__name__}")
        if exercise is None:
            raise ValueError(f"exercise= required for {type(payload).__name__}")
        return [
            {"role": "system", "content": system_prompt(payload)},
            {"role": "user", "content": build_prompt(payload, exercise)},
        ]

    def build_request(self, payload, max_tokens: int = 160, exercise=None) -> dict:
        return {
            "model": self.model,
            "messages": self.build_messages(payload, exercise),
            "max_tokens": max_tokens,
            "stream": False,
            # Rewording only; at the default the 9B misspells words now and then.
            "temperature": 0.1,
            # Qwen3.5 thinking would eat the whole budget — see module docstring.
            "enable_thinking": False,
        }

    def generate(
        self,
        payload,  # HoldAnalysis | LiveSnapshot
        max_tokens: int = 160,
        frame_bgr: Optional[np.ndarray] = None,
        exercise=None,  # required for HoldAnalysis / LiveSnapshot
    ) -> str:
        body = self.build_request(payload, max_tokens=max_tokens, exercise=exercise)
        response = self._post(f"{self.url}/chat/completions", body, self._timeout)
        text, problem = clean_reply(_message_text(response), payload, exercise)
        if problem is None:
            return text
        log.info("coach line rejected (%s): %s", problem, text)
        return fallback_line(payload, exercise)

    def warmup(self):
        """One short request at app start: proves the endpoint answers and
        primes mtplx's prefix cache with the shared system prompt."""
        from exercises.neck_stretch import NeckStretchLeft

        dummy = HoldAnalysis(
            exercise_name="warmup",
            score=50,
            mean_multiplier=0.5,
            violations=[RuleViolation("head_lateral_tilt", 0.5, "เอียงคอเพิ่ม")],
            in_target_ms=0,
            drift_count=0,
        )
        _ = self.generate(dummy, max_tokens=16, exercise=NeckStretchLeft())
