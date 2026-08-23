import json
import threading

from engine.events import STAGE_LLM, STAGE_ROUTINE, EventKind, EventLog


def test_append_assigns_increasing_seq_starting_at_one():
    log = EventLog(origin=100.0)
    a = log.append(EventKind.SET_STARTED, STAGE_ROUTINE, "set 1", ts=100.5)
    b = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=101.0)
    assert (a.seq, b.seq) == (1, 2)
    assert log.last_seq() == 2


def test_elapsed_is_relative_to_origin():
    log = EventLog(origin=100.0)
    ev = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=103.25)
    assert ev.elapsed_s == 3.25


def test_since_returns_only_newer_events():
    log = EventLog(origin=0.0)
    log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=1.0)
    second = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "2", ts=2.0)
    assert [e.seq for e in log.since(1)] == [second.seq]
    assert log.since(99) == []


def test_data_payload_round_trips_through_json():
    log = EventLog(origin=0.0)
    ev = log.append(
        EventKind.LLM_RESULT, STAGE_LLM, "ok", data={"latency_ms": 1234.5}, ts=1.0
    )
    parsed = json.loads(ev.to_json())
    assert parsed["kind"] == "llm_result"
    assert parsed["data"]["latency_ms"] == 1234.5


def test_maxlen_drops_oldest_but_keeps_seq_monotonic():
    log = EventLog(maxlen=3, origin=0.0)
    for i in range(5):
        log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, str(i), ts=float(i))
    assert [e.seq for e in log.all()] == [3, 4, 5]


def test_appends_are_thread_safe():
    log = EventLog(origin=0.0)

    def worker():
        for _ in range(100):
            log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "x", ts=0.0)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seqs = [e.seq for e in log.all()]
    assert len(set(seqs)) == 400


def test_writes_jsonl_sink_when_path_given(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(path=path, origin=0.0)
    log.append(EventKind.SESSION_START, STAGE_ROUTINE, "go", ts=0.0)
    log.append(EventKind.ROUTINE_COMPLETE, STAGE_ROUTINE, "done", ts=9.0)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["kind"] == "routine_complete"


def test_lazy_origin_first_append_adopts_timestamp():
    log = EventLog()  # no origin
    first = log.append(EventKind.SESSION_START, STAGE_ROUTINE, "start", ts=1000.0)
    assert first.elapsed_s == 0.0
    second = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "go", ts=1002.5)
    assert second.elapsed_s == 2.5


def test_set_origin_updates_future_elapsed():
    log = EventLog(origin=100.0)
    first = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "3", ts=105.0)
    assert first.elapsed_s == 5.0
    log.set_origin(200.0)
    second = log.append(EventKind.COUNTDOWN, STAGE_ROUTINE, "2", ts=203.0)
    assert second.elapsed_s == 3.0
