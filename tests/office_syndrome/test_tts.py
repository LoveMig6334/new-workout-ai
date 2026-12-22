import io
import threading
import time
import wave


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_pcm_to_wav_header():
    from feedback.tts import _pcm_to_wav

    pcm = b"\x00\x01" * 240  # 240 16-bit samples
    wav = _pcm_to_wav(pcm, sample_rate=24000)
    with wave.open(io.BytesIO(wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 240


def test_synthesize_falls_back_to_say_without_client(monkeypatch):
    from feedback.tts import GeminiTTS

    tts = GeminiTTS(api_key=None)  # no key -> no client
    assert tts._client is None
    monkeypatch.setattr(tts, "_synthesize_say", lambda text: b"AIFFDATA")
    audio, suffix = tts.synthesize("สวัสดี")
    assert audio == b"AIFFDATA"
    assert suffix == ".aiff"


def test_synthesize_falls_back_when_gemini_raises(monkeypatch):
    from feedback.tts import GeminiTTS

    tts = GeminiTTS(api_key=None)
    tts._client = object()  # pretend a client exists

    def boom(text):
        raise RuntimeError("network down")

    monkeypatch.setattr(tts, "_synthesize_gemini", boom)
    monkeypatch.setattr(tts, "_synthesize_say", lambda text: b"AIFFDATA")
    audio, suffix = tts.synthesize("สวัสดี")
    assert audio == b"AIFFDATA"
    assert suffix == ".aiff"


def test_synthesize_uses_gemini_when_available(monkeypatch):
    from feedback.tts import GeminiTTS

    tts = GeminiTTS(api_key=None)
    tts._client = object()
    monkeypatch.setattr(tts, "_synthesize_gemini", lambda text: b"WAVDATA")
    audio, suffix = tts.synthesize("hi")
    assert audio == b"WAVDATA"
    assert suffix == ".wav"


class _FakeTTS:
    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return (b"AUDIO", ".wav")


def test_precache_synthesizes_each_phrase():
    from feedback.tts import TTSWorker

    fake = _FakeTTS()
    w = TTSWorker(fake)
    w.precache({"count_3": "สาม", "done": "เยี่ยม"})
    assert sorted(fake.calls) == ["สาม", "เยี่ยม"]
    assert "count_3" in w._cue_cache and "done" in w._cue_cache


def test_play_cue_enqueues_cached_only():
    from feedback.tts import TTSWorker

    w = TTSWorker(_FakeTTS())
    w.precache({"count_3": "สาม"})
    w.play_cue("count_3")
    assert len(w._cue_queue) == 1
    w.play_cue("missing")  # unknown cue -> no-op
    assert len(w._cue_queue) == 1


def test_submit_feedback_is_drop_stale():
    from feedback.tts import TTSWorker

    w = TTSWorker(_FakeTTS())
    w.submit_feedback("a")
    w.submit_feedback("b")
    assert w._pending_feedback_text == "b"


def test_precache_reports_every_cue_through_on_clip_with_its_key():
    from feedback.tts import TTSWorker

    seen = []
    worker = TTSWorker(
        _FakeTTS(),
        on_clip=lambda a, s, k, t, key: seen.append((k, t, key)),
        player=lambda a, s: None,
    )
    worker.precache({"count_3": "สาม", "count_2": "สอง"})
    assert sorted(seen) == [("cue", "สอง", "count_2"), ("cue", "สาม", "count_3")]


def test_feedback_synthesis_reports_a_coach_clip_and_plays_it():
    from feedback.tts import TTSWorker

    played, clips, plays = [], [], []
    worker = TTSWorker(
        _FakeTTS(),
        on_clip=lambda a, s, k, t, key: clips.append((k, t, key)),
        player=lambda a, s: played.append(s),
        on_play=lambda k, t, key, started: plays.append((k, t, key, started)),
    )
    worker.start()
    try:
        worker.submit_feedback("เอียงคอเพิ่มอีกนิด")
        _wait_until(lambda: len(plays) == 2, timeout=2.0)
    finally:
        worker.stop()
    assert clips == [("coach", "เอียงคอเพิ่มอีกนิด", None)]
    assert played == [".wav"]
    assert plays == [
        ("coach", "เอียงคอเพิ่มอีกนิด", None, True),
        ("coach", "เอียงคอเพิ่มอีกนิด", None, False),
    ]


def test_cue_playback_reports_kind_text_and_key_at_play_time():
    from feedback.tts import TTSWorker

    plays = []
    worker = TTSWorker(
        _FakeTTS(),
        player=lambda a, s: None,
        on_play=lambda k, t, key, started: plays.append((k, t, key, started)),
    )
    worker.precache({"count_3": "สาม"})
    assert plays == []  # precache synthesizes but does not play
    worker.start()
    try:
        worker.play_cue("count_3")
        _wait_until(lambda: len(plays) == 2, timeout=2.0)
    finally:
        worker.stop()
    assert plays == [("cue", "สาม", "count_3", True), ("cue", "สาม", "count_3", False)]


def test_default_player_is_used_when_none_is_injected():
    from feedback.tts import TTSWorker

    worker = TTSWorker(_FakeTTS())
    assert worker._player is not None


def test_precache_persists_cues_to_disk_and_reuses_them(tmp_path):
    from feedback.tts import TTSWorker

    first = _FakeTTS()
    hits = TTSWorker(first).precache(
        {"count_3": "สาม", "done": "เยี่ยม"}, cache_dir=tmp_path
    )
    assert hits == 0
    assert sorted(first.calls) == ["สาม", "เยี่ยม"]
    assert len(list(tmp_path.glob("*.wav"))) == 2

    second = _FakeTTS()
    w = TTSWorker(second)
    hits = w.precache({"count_3": "สาม", "done": "เยี่ยม"}, cache_dir=tmp_path)
    assert hits == 2
    assert second.calls == []  # nothing re-synthesized
    assert w._cue_cache["count_3"] == (b"AUDIO", ".wav", "สาม")


def test_precache_cache_is_keyed_on_the_synthesizer_identity(tmp_path):
    from feedback.tts import TTSWorker, cue_cache_stem

    class _VoiceA(_FakeTTS):
        cache_id = "voxcpm2:coach.wav:10"

    class _VoiceB(_FakeTTS):
        cache_id = "voxcpm2:coach.wav:7"

    assert cue_cache_stem(_VoiceA(), "สาม") != cue_cache_stem(_VoiceB(), "สาม")
    assert cue_cache_stem(_VoiceA(), "สาม") == cue_cache_stem(_VoiceA(), "สาม")

    TTSWorker(_VoiceA()).precache({"count_3": "สาม"}, cache_dir=tmp_path)
    b = _VoiceB()
    hits = TTSWorker(b).precache({"count_3": "สาม"}, cache_dir=tmp_path)
    assert hits == 0 and b.calls == ["สาม"]  # a different voice does not hit


def test_precache_without_cache_dir_always_synthesizes():
    from feedback.tts import TTSWorker

    fake = _FakeTTS()
    assert TTSWorker(fake).precache({"count_3": "สาม"}) == 0
    assert fake.calls == ["สาม"]


def _wav(*parts, rate=16000):
    """Mono WAV from (seconds, amplitude) parts."""
    import numpy as np

    from feedback.tts import _pcm_to_wav

    pcm = np.concatenate([np.full(int(s * rate), a, dtype=np.int16) for s, a in parts])
    return _pcm_to_wav(pcm.tobytes(), sample_rate=rate)


def test_trim_silence_keeps_the_speech_and_leaves_other_bytes_alone():
    from feedback.tts import clip_seconds, trim_silence

    padded = _wav((1.3, 0), (0.5, 9000), (1.1, 0))  # the recorded "สอง" clip
    assert clip_seconds(padded) == 2.9
    assert 0.5 <= clip_seconds(trim_silence(padded)) <= 0.7
    silent = _wav((0.5, 0))
    assert trim_silence(silent) == silent
    assert trim_silence(b"AUDIO") == b"AUDIO" and clip_seconds(b"AUDIO") == 0.0


def test_feedback_that_would_overrun_its_deadline_is_not_played():
    from feedback.tts import TTSWorker

    class _LongTTS:
        def synthesize(self, text):
            return _wav((3.0, 9000)), ".wav"

    plays = []
    w = TTSWorker(
        _LongTTS(),
        player=lambda a, s: None,
        on_play=lambda k, t, key, started: started and plays.append(t),
    )
    w.start()
    try:
        w.submit_feedback("late", finish_by=time.monotonic() + 1.0)
        assert not _wait_until(lambda: plays, timeout=0.4)
        w.submit_feedback("fits", finish_by=time.monotonic() + 30.0)
        assert _wait_until(lambda: plays == ["fits"])
    finally:
        w.stop()


def test_a_late_countdown_number_is_skipped_but_other_cues_still_play():
    from feedback.tts import TTSWorker

    plays = []
    w = TTSWorker(
        _FakeTTS(),
        player=lambda a, s: time.sleep(0.2),
        on_play=lambda k, t, key, started: started and plays.append(key),
    )
    w.precache({"switch": "ก", "count_3": "สาม", "start": "ข"})
    w.play_cue("switch")
    w.play_cue("count_3", max_delay_s=0.05)
    w.play_cue("start")
    w.start()
    try:
        assert _wait_until(lambda: "start" in plays)
    finally:
        w.stop()
    assert plays == ["switch", "start"]


def test_a_standard_line_reuses_its_cached_clip():
    from feedback.tts import TTSWorker

    fake = _FakeTTS()
    w = TTSWorker(fake)
    w.precache({"good_1": "ดีมากค่ะ"})
    assert w._feedback_audio("ดีมากค่ะ") == (b"AUDIO", ".wav")
    assert fake.calls == ["ดีมากค่ะ"]


def test_clear_drops_what_has_not_been_played_yet():
    from feedback.tts import TTSWorker

    synthesizing, release, played = threading.Event(), threading.Event(), []

    class _Slow:
        def synthesize(self, text):
            if text == "ช้า":
                synthesizing.set()
                release.wait(2.0)
            return b"x", ".wav"

    def on_play(kind, text, key, started):
        if started:
            played.append(text)

    w = TTSWorker(_Slow(), player=lambda a, s: None, on_play=on_play)
    w.precache({"done": "จบ"})
    w.start()
    try:
        w.submit_feedback("ช้า")
        assert synthesizing.wait(2.0)
        w.play_cue("done")
        w.clear()
        release.set()
        time.sleep(0.2)
        assert played == []
        w.play_cue("done")  # still usable afterwards
        time.sleep(0.2)
        assert played == ["จบ"]
    finally:
        w.stop()
