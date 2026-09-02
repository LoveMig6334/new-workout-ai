"""Page-level CSS so the 5-step grid + timeline fit a single screen. Pure
string builders — no Streamlit import — so they stay unit-testable."""

from __future__ import annotations


def page_css(video_h: int) -> str:
    """Tighten Streamlit's chrome so the grid never forces a vertical scroll:

    - hide Streamlit's own header bar (Deploy / ⋮) and its auto-generated
      multipage nav — `src/webui/pages/` is a *package*, not Streamlit pages,
      but a `pages/` dir beside `app.py` makes Streamlit list it anyway;
    - hide the sidebar's native collapse chevron (it lives in the hidden header
      when collapsed, so it could never be re-expanded) — the rail's own
      ◀ Minimize / ☰ pair replaces it;
    - shrink the vertical gap between elements and the top padding;
    - cap the camera / pose images (panels 1-2) at `video_h` px; the chart
      panels size themselves through their plotly `height`.
    """
    return f"""<style>
header[data-testid="stHeader"] {{ display: none; }}
[data-testid="stSidebarNav"] {{ display: none; }}
[data-testid="stSidebarCollapseButton"] {{ display: none; }}
[data-testid="stAppDeployButton"] {{ display: none; }}
.block-container {{ padding-top: 0.6rem; padding-bottom: 0.2rem; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 1.2rem; }}
[data-testid="stVerticalBlock"] {{ gap: 0.35rem; }}
[data-testid="stImage"] img {{
  max-height: {int(video_h)}px; width: auto; max-width: 100%;
  display: block; margin: 0 auto; object-fit: contain;
}}
.stage-status {{ text-align: right; white-space: nowrap; }}
.stage-status code {{ white-space: nowrap; }}
</style>"""
