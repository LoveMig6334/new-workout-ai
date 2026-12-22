"""`feedback/llm.py` — the HTTP client for the local-mtp Qwen endpoint.

Pure-logic: the transport and the `local-mtp` subprocess are injected, so no
server, no weights, no network.
"""

from __future__ import annotations

import subprocess

import pytest

from analysis.types import HoldAnalysis, HoldState, LiveSnapshot, RuleViolation
from exercises.neck_stretch import NeckStretchLeft
from feedback import llm as llm_mod
from feedback.llm import LLMServerError, ThaiCoachLLM, ensure_server, start_server
from feedback.coach_rules import fallback_line
from feedback.prompt_th import SYSTEM_TH_HOLD


def _hold():
    return HoldAnalysis(
        exercise_name="neck_stretch_left",
        score=88,
        mean_multiplier=0.8,
        violations=[],
        in_target_ms=20_000,
        drift_count=1,
    )


def _live():
    return LiveSnapshot(
        exercise_name="neck_stretch_left",
        state=HoldState.HOLDING,
        progress_ratio=0.4,
        current_violations=[RuleViolation("head_lateral_tilt", 0.5, "เอียงคอเพิ่ม")],
    )


class _Transport:
    """Records the request and answers with a canned OpenAI-style completion."""

    def __init__(self, content="ค้างไว้แบบนี้ ดีมาก", response=None):
        self.calls = []
        self._response = response or {
            "choices": [{"message": {"role": "assistant", "content": content}}]
        }

    def __call__(self, url, body, timeout):
        self.calls.append((url, body, timeout))
        return self._response


def _client(transport=None, **kw):
    """A client whose endpoint is 'already healthy' so __init__ never spawns."""
    kw.setdefault("url", "http://127.0.0.1:9999/v1")
    kw.setdefault("model", "test-model")
    kw.setdefault("transport", transport or _Transport())
    return ThaiCoachLLM(autostart=False, **kw)


@pytest.fixture(autouse=True)
def _fake_health(monkeypatch):
    monkeypatch.setattr(llm_mod, "server_healthy", lambda url=None, timeout=3.0: True)


# --- request shape ---------------------------------------------------------


def test_generate_posts_chat_completion_with_thinking_off():
    t = _Transport()
    c = _client(t)
    text = c.generate(_live(), max_tokens=64, exercise=NeckStretchLeft())
    assert text == "ค้างไว้แบบนี้ ดีมากนะคะ"  # spoken lines end politely
    url, body, timeout = t.calls[0]
    assert url == "http://127.0.0.1:9999/v1/chat/completions"
    assert body["model"] == "test-model"
    assert body["max_tokens"] == 64
    assert body["stream"] is False
    # Qwen3.5 thinking eats the whole budget and returns an empty phrase —
    # the flag is the difference between 0.6 s of coaching and nothing.
    assert body["enable_thinking"] is False
    assert timeout == llm_mod.DEFAULT_REQUEST_TIMEOUT_S


def test_messages_are_system_plus_user_and_dispatch_on_payload():
    c = _client()
    live = c.build_messages(_live(), NeckStretchLeft())
    hold = c.build_messages(_hold(), NeckStretchLeft())
    for msgs in (live, hold):
        assert [m["role"] for m in msgs] == ["system", "user"]
        assert msgs[0]["content"] == SYSTEM_TH_HOLD
    assert live[1]["content"] != hold[1]["content"]


def test_exercise_is_required_for_both_payloads():
    c = _client()
    with pytest.raises(ValueError):
        c.generate(_hold())
    with pytest.raises(ValueError):
        c.generate(_live())


def test_unknown_payload_type_is_rejected():
    with pytest.raises(TypeError):
        _client().generate({"not": "a payload"}, exercise=NeckStretchLeft())


def test_frame_kwarg_is_accepted_and_ignored():
    t = _Transport()
    _client(t).generate(_hold(), frame_bgr=object(), exercise=NeckStretchLeft())
    assert "image" not in str(t.calls[0][1])


# --- response handling -----------------------------------------------------


def test_think_block_is_stripped_from_content():
    t = _Transport(content="<think>reasoning…</think>\nยืดต่ออีกนิด")
    assert _client(t).generate(_hold(), exercise=NeckStretchLeft()) == "ยืดต่ออีกนิดนะคะ"


def test_male_particles_in_the_reply_are_made_female():
    # The coach voice is female; a 9B model sometimes still says ครับ.
    t = _Transport(content="ดึงศีรษะกลับมาให้ตรงนะครับ")
    assert (
        _client(t).generate(_hold(), exercise=NeckStretchLeft())
        == "ดึงศีรษะกลับมาให้ตรงนะคะ"
    )


def test_reasoning_content_is_ignored_and_empty_content_becomes_the_safe_line():
    t = _Transport(
        response={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "x",
                    }
                }
            ]
        }
    )
    ex = NeckStretchLeft()
    assert _client(t).generate(_hold(), exercise=ex) == fallback_line(_hold(), ex)


def test_a_reply_about_another_body_part_is_replaced_by_the_safe_line():
    t = _Transport(content="ดึงเข่าขวาเข้าหาอกให้ลึกขึ้นอีกนิดค่ะ")
    ex = NeckStretchLeft()
    assert _client(t).generate(_live(), exercise=ex) == fallback_line(_live(), ex)


def test_malformed_completion_raises_server_error():
    t = _Transport(response={"error": "nope"})
    with pytest.raises(LLMServerError):
        _client(t).generate(_hold(), exercise=NeckStretchLeft())


def test_transport_errors_propagate_for_the_worker_to_report():
    def boom(url, body, timeout):
        raise LLMServerError("endpoint unreachable")

    with pytest.raises(LLMServerError, match="unreachable"):
        _client(boom).generate(_hold(), exercise=NeckStretchLeft())


def test_warmup_sends_one_short_request():
    t = _Transport()
    _client(t).warmup()
    assert len(t.calls) == 1
    assert t.calls[0][1]["max_tokens"] == 16


# --- configuration ---------------------------------------------------------


def test_defaults_point_at_the_local_mtp_9b_endpoint(monkeypatch):
    for k in ("WORKOUT_LLM_URL", "WORKOUT_LLM_MODEL", "WORKOUT_LLM_MODEL_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert llm_mod.base_url() == "http://127.0.0.1:8001/v1"
    assert llm_mod.model_id() == "qwen3.5-9b-mtplx-speed"
    assert llm_mod.model_key() == "9b"
    c = ThaiCoachLLM(autostart=False, transport=_Transport())
    assert c.url == "http://127.0.0.1:8001/v1"
    assert c.model == "qwen3.5-9b-mtplx-speed"
    assert "9B" in c.label


def test_env_overrides_url_model_and_key(monkeypatch):
    monkeypatch.setenv("WORKOUT_LLM_URL", "http://10.0.0.5:8000/v1/")
    monkeypatch.setenv("WORKOUT_LLM_MODEL", "qwen3.8-27b-mtplx-speed")
    monkeypatch.setenv("WORKOUT_LLM_MODEL_KEY", "27b")
    assert llm_mod.base_url() == "http://10.0.0.5:8000/v1"
    assert llm_mod.model_key() == "27b"
    c = ThaiCoachLLM(autostart=False, transport=_Transport())
    assert c.url == "http://10.0.0.5:8000/v1"
    assert c.model == "qwen3.8-27b-mtplx-speed"


@pytest.mark.parametrize("value,expected", [("1", True), ("0", False), ("off", False)])
def test_autostart_env_switch(monkeypatch, value, expected):
    monkeypatch.setenv("WORKOUT_LLM_AUTOSTART", value)
    assert llm_mod.autostart_enabled() is expected


def test_init_without_autostart_fails_fast_when_endpoint_is_down(monkeypatch):
    monkeypatch.setattr(llm_mod, "server_healthy", lambda url=None, timeout=3.0: False)
    with pytest.raises(LLMServerError, match="not answering"):
        ThaiCoachLLM(autostart=False, transport=_Transport())


# --- ensure_server / start_server ------------------------------------------


def _completed(rc=0, out="local-mtp: [9b] started (pid 1)", err=""):
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr=err)


def test_ensure_server_skips_local_mtp_when_already_healthy():
    runs = []
    status = ensure_server(
        "http://x/v1", healthy=lambda: True, run=lambda *a, **k: runs.append(a)
    )
    assert status == "already running"
    assert runs == []


def test_ensure_server_starts_then_waits_for_health(monkeypatch):
    monkeypatch.setattr(llm_mod, "find_local_mtp", lambda: "/fake/local-mtp")
    runs = []
    probes = iter([False, False, True])

    def run(cmd, **kw):
        runs.append((cmd, kw))
        return _completed()

    slept = []
    status = ensure_server(
        "http://x/v1",
        key="9b",
        healthy=lambda: next(probes),
        run=run,
        sleep=slept.append,
        timeout=30,
    )
    assert status == "started"
    assert runs[0][0] == ["/fake/local-mtp", "start", "9b"]
    assert "VIRTUAL_ENV" not in runs[0][1]["env"]
    assert len(slept) == 1  # one miss after the spawn, then healthy


def test_ensure_server_times_out_with_a_hint(monkeypatch):
    monkeypatch.setattr(llm_mod, "find_local_mtp", lambda: "/fake/local-mtp")
    with pytest.raises(LLMServerError, match="local-mtp status"):
        ensure_server(
            "http://x/v1",
            healthy=lambda: False,
            run=lambda *a, **k: _completed(),
            sleep=lambda s: None,
            timeout=0,
        )


def test_start_server_surfaces_local_mtp_refusal(monkeypatch):
    monkeypatch.setattr(llm_mod, "find_local_mtp", lambda: "/fake/local-mtp")
    err = (
        "local-mtp: [9b] refusing to start: cannot co-reside with running [flash].\n"
        "local-mtp: stop them first:  local-mtp stop flash\n"
    )
    with pytest.raises(LLMServerError, match="co-reside"):
        start_server("9b", run=lambda *a, **k: _completed(rc=3, out="", err=err))


def test_missing_local_mtp_script_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(llm_mod, "find_local_mtp", lambda: None)
    with pytest.raises(LLMServerError, match="local-mtp"):
        start_server("9b", run=lambda *a, **k: _completed())


def test_find_local_mtp_honours_explicit_path(monkeypatch, tmp_path):
    script = tmp_path / "local-mtp"
    script.write_text("#!/bin/sh\n")
    monkeypatch.setenv("WORKOUT_LOCAL_MTP", str(script))
    assert llm_mod.find_local_mtp() == str(script)
    monkeypatch.setenv("WORKOUT_LOCAL_MTP", str(tmp_path / "missing"))
    assert llm_mod.find_local_mtp() is None
