import json
from datetime import datetime

from engine.session import SessionPaths


def test_create_builds_the_run_layout(tmp_path):
    s = SessionPaths.create(tmp_path, now=datetime(2026, 8, 23, 14, 5, 12))
    assert s.session_id == "2026-08-23T14-05-12"
    assert s.root == tmp_path / "2026-08-23T14-05-12"
    assert s.audio_dir.is_dir()
    assert s.events_path.name == "events.jsonl"
    assert s.metrics_path.name == "metrics.csv"


def test_explicit_session_id_wins(tmp_path):
    s = SessionPaths.create(tmp_path, session_id="rehearsal")
    assert s.session_id == "rehearsal"
    assert (tmp_path / "rehearsal" / "audio").is_dir()


def test_manifest_round_trips(tmp_path):
    s = SessionPaths.create(tmp_path, session_id="run1")
    s.write_manifest({"exercise": "neck_stretch", "score": 87})
    assert s.read_manifest()["score"] == 87
    assert json.loads(s.manifest_path.read_text(encoding="utf-8"))["exercise"] == (
        "neck_stretch"
    )


def test_read_manifest_returns_empty_dict_when_absent(tmp_path):
    s = SessionPaths.create(tmp_path, session_id="run1")
    assert s.read_manifest() == {}


def test_list_sessions_is_newest_first_and_skips_non_sessions(tmp_path):
    SessionPaths.create(tmp_path, session_id="2026-08-23T10-00-00")
    SessionPaths.create(tmp_path, session_id="2026-08-23T12-00-00")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    ids = [s.session_id for s in SessionPaths.list_sessions(tmp_path)]
    assert ids == ["2026-08-23T12-00-00", "2026-08-23T10-00-00"]


def test_list_sessions_on_missing_dir_is_empty(tmp_path):
    assert SessionPaths.list_sessions(tmp_path / "nope") == []
