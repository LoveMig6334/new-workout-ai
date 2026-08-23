"""Component 5: the TTS voice, and the replayable clip archive.

Live audio plays on the laptop's speakers (TTSWorker -> afplay). Everything
synthesized is also archived as MP3, and listed here so any clip can be replayed
in the browser afterwards.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from webui.components.stage_card import stage_card

_MAX_ROWS = 12
_TEXT_LIMIT = 60


def clip_label(clip) -> str:
    text = clip.text if len(clip.text) <= _TEXT_LIMIT else clip.text[:_TEXT_LIMIT] + "…"
    duration = f" · {clip.duration_s:.1f}s" if clip.duration_s > 0 else ""
    return f"{clip.clip_id} · {clip.kind}{duration} — {text}"


def audio_mime(fmt: str) -> str:
    """`st.audio` needs an explicit MIME type for non-wav data."""
    return "audio/mpeg" if fmt == "mp3" else f"audio/{fmt}"


def player(clip, audio_dir: Path | str) -> None:
    """Shared with the Log page. `clip.path` is relative to the session's
    audio dir, so resolve it first."""
    path = clip.resolve(audio_dir)
    if path.exists():
        st.audio(str(path), format=audio_mime(clip.fmt))
    else:
        st.caption(f"missing file: {path}")


def audio_panel(snapshot, audio_dir: Path | str) -> None:
    voice = snapshot.voice
    clips = list(voice.clips)
    status = "active" if voice.speaking else ("ok" if clips else "pending")
    with stage_card("5 · Voice (TTS) + replay archive", status, f"{len(clips)} clips"):
        st.caption(
            f"engine: **{voice.engine}** · plays on the laptop speakers, archived "
            f"as MP3 for replay"
        )
        if voice.last_clip is not None:
            st.markdown(f"**Latest:** {clip_label(voice.last_clip)}")
            player(voice.last_clip, audio_dir)
        if not clips:
            st.info("Cue clips are pre-synthesized at startup and appear here.")


def audio_archive(clips, audio_dir: Path | str) -> None:
    """The replay list. Home wraps this in its own 2 s fragment (slower than the
    0.6 s feedback tick) so a dozen `st.audio` players are not rebuilt on every
    coaching update. Reads `clips` fresh each call — never bind them as fragment
    arguments, Streamlit replays a fragment with the args of its *first* call."""
    if not clips:
        return
    st.markdown("**Archive**")
    newest = list(reversed(clips))
    for clip in newest[:_MAX_ROWS]:
        with st.expander(clip_label(clip), expanded=False):
            player(clip, audio_dir)
    if len(newest) > _MAX_ROWS:
        with st.expander(f"…{len(newest) - _MAX_ROWS} older clips"):
            for clip in newest[_MAX_ROWS:]:
                st.caption(clip_label(clip))
                player(clip, audio_dir)
