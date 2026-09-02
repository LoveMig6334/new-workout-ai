import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from main import build_command  # noqa: E402


def test_command_runs_the_dashboard_module():
    cmd = build_command([])
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert cmd[4].endswith("src/webui/app.py")


def test_extra_args_are_forwarded_to_streamlit():
    cmd = build_command(["--server.port", "8600"])
    assert cmd[-2:] == ["--server.port", "8600"]


def test_app_path_is_absolute_so_cwd_does_not_matter():
    assert Path(build_command([])[4]).is_absolute()


def test_post_script_gc_is_disabled_and_user_args_still_win():
    # Streamlit's default post-run gc.collect(2) stalls the engine thread; the
    # launcher must switch it off regardless of cwd, but the user's own argv
    # must come after it so an explicit override is honoured.
    cmd = build_command(["--runner.postScriptGC", "true"])
    flag_positions = [i for i, a in enumerate(cmd) if a == "--runner.postScriptGC"]
    assert len(flag_positions) == 2
    assert cmd[flag_positions[0] + 1] == "false"
    assert cmd[flag_positions[1] + 1] == "true"


# --- local-mtp LLM endpoint head start -------------------------------------

import subprocess  # noqa: E402

from main import llm_start_command, start_llm_endpoint  # noqa: E402


def _env(tmp_path, **extra):
    script = tmp_path / "local-mtp"
    script.write_text("#!/bin/sh\n")
    env = {"WORKOUT_LOCAL_MTP": str(script), "VIRTUAL_ENV": "/proj/.venv"}
    env.update(extra)
    return env, str(script)


def test_launcher_starts_the_9b_endpoint_by_default(tmp_path):
    env, script = _env(tmp_path)
    assert llm_start_command(env) == [script, "start", "9b"]


def test_launcher_honours_model_key_override(tmp_path):
    env, script = _env(tmp_path, WORKOUT_LLM_MODEL_KEY="27b")
    assert llm_start_command(env) == [script, "start", "27b"]


def test_launcher_skips_endpoint_when_autostart_off_or_fake_engine(tmp_path):
    assert llm_start_command(_env(tmp_path, WORKOUT_LLM_AUTOSTART="0")[0]) is None
    assert llm_start_command(_env(tmp_path, WORKOUT_UI_ENGINE="fake")[0]) is None


def test_launcher_skips_endpoint_when_script_is_missing(tmp_path):
    env = {"WORKOUT_LOCAL_MTP": str(tmp_path / "nope"), "PATH": str(tmp_path)}
    assert llm_start_command(env) is None


def test_start_llm_endpoint_runs_local_mtp_without_the_project_venv(tmp_path):
    env, script = _env(tmp_path)
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="started", stderr="")

    assert start_llm_endpoint(run=run, env=env) is True
    assert calls[0][0] == [script, "start", "9b"]
    assert "VIRTUAL_ENV" not in calls[0][1]["env"]


def test_start_llm_endpoint_failure_is_not_fatal(tmp_path, capsys):
    env, _ = _env(tmp_path)

    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="refusing")

    assert start_llm_endpoint(run=run, env=env) is False
    assert "refusing" in capsys.readouterr().err

    def raises(cmd, **kw):
        raise OSError("no such file")

    assert start_llm_endpoint(run=raises, env=env) is False
