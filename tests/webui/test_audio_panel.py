from engine.audio_archive import AudioClip
from webui.components.audio_panel import audio_mime, clip_label


def _clip(**kw):
    base = dict(
        clip_id="0007",
        kind="coach",
        text="เอียงศีรษะไปทางซ้ายอีกนิด",
        path="0007_coach.mp3",  # relative to the session audio dir
        ts=42.0,
        duration_s=2.4,
        fmt="mp3",
    )
    base.update(kw)
    return AudioClip(**base)


def test_label_shows_id_kind_and_duration():
    label = clip_label(_clip())
    assert "0007" in label
    assert "coach" in label
    assert "2.4s" in label


def test_label_includes_the_thai_text():
    assert "เอียงศีรษะ" in clip_label(_clip())


def test_long_text_is_truncated():
    label = clip_label(_clip(text="ก" * 200))
    assert "…" in label
    assert len(label) < 120


def test_unknown_duration_is_omitted_not_shown_as_zero():
    assert "0.0s" not in clip_label(_clip(duration_s=0.0))


def test_audio_mime_maps_mp3_to_mpeg_and_passes_others_through():
    assert audio_mime("mp3") == "audio/mpeg"
    assert audio_mime("wav") == "audio/wav"
    assert audio_mime("aiff") == "audio/aiff"
