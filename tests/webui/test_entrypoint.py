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

