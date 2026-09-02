"""Step 3: the COCO-17 skeleton from step 2, drawn on a 2D plane.

The demo no longer runs MotionBERT (see CLAUDE.md "2D-direct measurement" —
the 3D lift was unreliable for seated desk framing and only ever a
visualization). This panel plots the *same* keypoints the scorer reads, so
what the audience sees is exactly what is measured: bones from
`engine.overlay.SKELETON`, joints gated on confidence, the shoulder line and
the mid-shoulder → nose tilt reference.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from analysis.angles import L_SHOULDER, NOSE, R_SHOULDER
from engine.overlay import SKELETON
from webui.components.stage_card import stage_card

_BONE_COLOR = "#4cc9f0"
_JOINT_COLOR = "#90ee90"
_SHOULDER_COLOR = "#ffb347"
_TILT_COLOR = "#ff6b6b"


def skeleton_figure(
    kps,
    scores,
    frame_w: int,
    frame_h: int,
    threshold: float = 0.3,
    height: int = 300,
    mirror: bool = True,
) -> go.Figure:
    """`kps` are frame-pixel COCO-17 coordinates (y down). `mirror=True` gives
    the selfie view the camera / pose panels use, so the plot and the video
    agree on left vs right."""
    fig = go.Figure()
    if kps is None or scores is None or frame_w <= 0 or frame_h <= 0:
        fig.add_annotation(
            text="Waiting for keypoints…", showarrow=False, font=dict(size=13)
        )
    else:
        pts = np.asarray(kps, dtype=np.float32).copy()
        conf = np.asarray(scores, dtype=np.float32)
        if mirror:
            pts[:, 0] = frame_w - pts[:, 0]
        vis = conf >= threshold

        def _seg(a, b, color, width, name):
            fig.add_trace(
                go.Scatter(
                    x=[float(pts[a, 0]), float(pts[b, 0])],
                    y=[float(pts[a, 1]), float(pts[b, 1])],
                    mode="lines",
                    line=dict(color=color, width=width),
                    hoverinfo="skip",
                    showlegend=False,
                    name=name,
                )
            )

        for a, b in SKELETON:
            if vis[a] and vis[b]:
                _seg(a, b, _BONE_COLOR, 4, "bone")
        if vis[L_SHOULDER] and vis[R_SHOULDER]:
            _seg(L_SHOULDER, R_SHOULDER, _SHOULDER_COLOR, 4, "shoulders")
            if vis[NOSE]:
                mid = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2.0
                fig.add_trace(
                    go.Scatter(
                        x=[float(mid[0]), float(pts[NOSE, 0])],
                        y=[float(mid[1]), float(pts[NOSE, 1])],
                        mode="lines",
                        line=dict(color=_TILT_COLOR, width=3),
                        hoverinfo="skip",
                        showlegend=False,
                        name="tilt",
                    )
                )
        fig.add_trace(
            go.Scatter(
                x=pts[vis, 0].tolist(),
                y=pts[vis, 1].tolist(),
                mode="markers",
                marker=dict(size=7, color=_JOINT_COLOR),
                text=[f"{i}: {conf[i]:.2f}" for i in np.flatnonzero(vis)],
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
                name="joints",
            )
        )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=int(height),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[0, max(frame_w, 1)], fixedrange=True),
        # Image coordinates: y grows downward, so flip the axis.
        yaxis=dict(
            visible=False,
            range=[max(frame_h, 1), 0],
            scaleanchor="x",
            scaleratio=1,
            fixedrange=True,
        ),
    )
    return fig


def skeleton_panel(snapshot, height: int = 300) -> None:
    pose, cam = snapshot.pose, snapshot.camera
    with stage_card(
        "3 · 2D skeleton",
        "ok" if pose.ok else "pending",
        f"{pose.mean_score:.2f} conf",
    ):
        st.plotly_chart(
            skeleton_figure(
                pose.keypoints, pose.scores, cam.frame_w, cam.frame_h, height=height
            ),
            width="stretch",
            key="skeleton2d",
        )
        st.caption("Same keypoints the scorer reads · mirrored to match the camera")
