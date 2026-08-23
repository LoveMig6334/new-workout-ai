import io
import json
import wave
from pathlib import Path

from engine.audio_archive import AudioArchive, AudioClip


def _wav_bytes(seconds: float = 0.5, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _fake_encoder_ok(src, dst, bitrate="96k"):
    dst.write_bytes(b"ID3fake-mp3")
    return True


def _fake_encoder_missing(src, dst, bitrate="96k"):
    return False


def test_save_writes_mp3_and_returns_clip(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    clip = archive.save(_wav_bytes(), ".wav", "coach", "เอียงคอเพิ่ม", ts=12.5)
    assert clip.fmt == "mp3"
    assert clip.path == "0001_coach.mp3"  # Thai text -> no ASCII slug survives
    assert clip.resolve(tmp_path).exists()
    assert clip.kind == "coach"
    assert clip.text == "เอียงคอเพิ่ม"


def test_clip_ids_are_sequential_and_zero_padded(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    a = archive.save(_wav_bytes(), ".wav", "cue", "สาม", ts=0.0)
    b = archive.save(_wav_bytes(), ".wav", "cue", "สอง", ts=1.0)
    assert (a.clip_id, b.clip_id) == ("0001", "0002")


def test_explicit_slug_wins_and_text_slug_is_ascii_only(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    cue = archive.save(_wav_bytes(), ".wav", "cue", "สาม", ts=0.0, slug="count_3")
    assert cue.path == "0001_cue_count_3.mp3"
    mixed = archive.save(_wav_bytes(), ".wav", "coach", "ดีมาก  Set 2!", ts=1.0)
    assert mixed.path == "0002_coach_Set_2.mp3"


def test_duration_is_read_from_the_wav_header(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    clip = archive.save(_wav_bytes(seconds=0.75), ".wav", "coach", "x", ts=0.0)
    assert abs(clip.duration_s - 0.75) < 0.01


def test_falls_back_to_the_source_format_when_encoding_fails(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_missing)
    clip = archive.save(_wav_bytes(), ".wav", "coach", "x", ts=0.0)
    assert clip.fmt == "wav"
    assert clip.path.endswith(".wav")


def test_non_wav_source_keeps_duration_zero_but_still_archives(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_missing)
    clip = archive.save(b"FORMxxxxAIFF", ".aiff", "cue", "หนึ่ง", ts=0.0)
    assert clip.fmt == "aiff"
    assert clip.duration_s == 0.0


def test_write_index_round_trips(tmp_path):
    archive = AudioArchive(tmp_path, encoder=_fake_encoder_ok)
    archive.save(_wav_bytes(), ".wav", "cue", "สาม", ts=0.0)
    archive.save(_wav_bytes(), ".wav", "coach", "ดีมาก", ts=3.0)
    archive.write_index()
    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert [c["kind"] for c in data] == ["cue", "coach"]
    assert data[0]["path"] == "0001_cue.mp3"  # relative to audio_dir, not absolute
    loaded = AudioArchive.load_index(tmp_path)
    assert [c.text for c in loaded] == ["สาม", "ดีมาก"]
    assert isinstance(loaded[0], AudioClip)
    assert not Path(loaded[0].path).is_absolute()
    assert all(c.resolve(tmp_path).exists() for c in loaded)


def test_load_index_on_missing_file_is_empty(tmp_path):
    assert AudioArchive.load_index(tmp_path) == ()
