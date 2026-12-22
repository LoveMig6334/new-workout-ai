import time
from feedback.worker import LLMWorker
from analysis.types import HoldAnalysis


class FakeLLM:
    def __init__(self, delay: float = 0.05):
        self.delay = delay
        self.calls = 0

    def generate(self, payload, max_tokens: int = 120, frame_bgr=None, **kwargs) -> str:
        time.sleep(self.delay)
        self.calls += 1
        return f"feedback for rep {payload.drift_count}"


def make_hold(idx: int) -> HoldAnalysis:
    return HoldAnalysis(
        exercise_name="neck_stretch_left",
        score=80,
        mean_multiplier=0.8,
        violations=[],
        in_target_ms=20_000,
        drift_count=idx,
    )


def test_worker_returns_feedback_async():
    llm = FakeLLM(delay=0.05)
    w = LLMWorker(llm)
    w.start()
    try:
        w.submit(make_hold(0))
        deadline = time.monotonic() + 2.0
        text = None
        while time.monotonic() < deadline:
            text = w.latest()
            if text:
                break
            time.sleep(0.01)
        assert text == "feedback for rep 0"
    finally:
        w.stop()


def test_worker_drops_stale_submissions():
    llm = FakeLLM(delay=0.2)
    w = LLMWorker(llm)
    w.start()
    try:
        for i in range(5):
            w.submit(make_hold(i))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if w.latest() == "feedback for rep 4":
                break
            time.sleep(0.05)
        assert llm.calls <= 2
        assert w.latest() == "feedback for rep 4"
    finally:
        w.stop()


def test_latest_for_only_answers_for_the_payload_that_was_submitted():
    class _Echo:
        def generate(self, payload):
            return f"reply to {payload[0]}"

    first, second = ["live"], ["live"]  # equal, but not the same request
    w = LLMWorker(_Echo())
    w.start()
    try:
        w.submit(first)
        deadline = time.monotonic() + 2.0
        while w.latest_for(first) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert w.latest_for(first) == "reply to live"
        assert w.latest_for(second) is None
    finally:
        w.stop()
