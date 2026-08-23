"""Regression guard for the dashboard freeze (see `webui/pages/home.py`).

Streamlit removes a fragment's still-unsent deltas from the browser queue right
before that fragment reruns (`ForwardMsgQueue.clear(fragment_ids_this_run=…)`).
If a `run_every` fragment's own container block has a *later sibling that some
other owner wrote*, that drop leaves a hole in the delta stream: the browser is
handed child index N+1 of a block it only knows N children for, `addBlock`
throws "Bad delta path index …" inside a React commit, and the entire app
unmounts — the freeze, plus the websocket teardown traceback on the server.

The invariant that makes the hole impossible: no fragment-owned block may have a
later sibling belonging to a different owner. In practice that means calling
each `run_every` fragment as the only child of a container the *main script*
owns, which is what `home.render` and `log._render_live` do.
"""

from pathlib import Path

import pytest
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from streamlit.runtime.forward_msg_queue import ForwardMsgQueue
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "src" / "webui" / "app.py")


@pytest.fixture(autouse=True)
def fake_engine_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKOUT_UI_ENGINE", "fake")
    monkeypatch.setenv("WORKOUT_RUNS_DIR", str(tmp_path))
    from webui.runtime import get_engine

    get_engine.clear()
    yield
    get_engine.clear()


def _capture_one_run(at) -> list[ForwardMsg]:
    """Re-run the script once, returning every ForwardMsg it enqueued."""
    captured: list[ForwardMsg] = []
    ForwardMsgQueue.on_before_enqueue_msg(captured.append)
    try:
        at.run()
    finally:
        ForwardMsgQueue.on_before_enqueue_msg(None)
    assert not at.exception
    return captured


def _owners(msgs) -> dict[tuple[int, ...], str]:
    """delta_path -> the fragment id that owns it ("" for the main script)."""
    owners: dict[tuple[int, ...], str] = {}
    for msg in msgs:
        if msg.WhichOneof("type") != "delta":
            continue
        owners[tuple(msg.metadata.delta_path)] = msg.delta.fragment_id
    return owners


def droppable_holes(msgs) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Fragment-owned blocks followed by a sibling a different owner wrote.

    Those are exactly the pairs where dropping the first (because its fragment
    is about to rerun) while keeping the second hands the browser an
    out-of-range child index.
    """
    owners = _owners(msgs)
    holes = []
    for path, owner in owners.items():
        if not owner or not path:
            continue
        parent, index = path[:-1], path[-1]
        for other, other_owner in owners.items():
            if (
                len(other) == len(path)
                and other[:-1] == parent
                and other[-1] > index
                and other_owner != owner
            ):
                holes.append((path, other))
                break
    return sorted(holes)


def _at_with_running_engine():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    # Two-phase Start: build the engine, then begin the routine. Home only
    # renders its seven `run_every` fragments once an engine exists.
    for _ in range(2):
        start = next((b for b in at.button if b.key == "ctl_start"), None)
        if start is None or start.disabled:
            break
        start.click().run()
    assert not at.exception
    return at


def test_home_fragments_cannot_punch_a_hole_in_the_element_tree():
    at = _at_with_running_engine()
    msgs = _capture_one_run(at)
    # Sanity: the run really did render fragments, else this passes vacuously.
    assert any(m.WhichOneof("type") == "delta" and m.delta.fragment_id for m in msgs), (
        "Home never rendered its run_every fragments — the assertion below is vacuous"
    )
    assert not droppable_holes(msgs)


def test_log_page_fragment_cannot_punch_a_hole_in_the_element_tree():
    at = _at_with_running_engine()
    log_button = next(b for b in at.sidebar.button if "Log" in b.label)
    log_button.click().run()
    msgs = _capture_one_run(at)
    assert any(m.WhichOneof("type") == "delta" and m.delta.fragment_id for m in msgs), (
        "the Log page never rendered its run_every fragment"
    )
    assert not droppable_holes(msgs)
