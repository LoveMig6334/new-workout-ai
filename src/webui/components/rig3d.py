"""The 3-D rig panel — MotionBERT-Lite output, VISUALIZATION ONLY.

Measurements come from 2D keypoints (see CLAUDE.md "2D-direct measurement");
this panel exists to show the lift, not to justify a score. The caption says so
explicitly so the demo audience is never misled.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from engine.overlay import H36M_BONES
from webui.components.stage_card import stage_card
from webui.format import fmt_ms

_BONE_COLOR = "#4cc9f0"
_JOINT_COLOR = "#90ee90"


def rig_figure(rig, conf, threshold: float = 0.3) -> go.Figure:
    fig = go.Figure()
    if rig is None:
        fig.add_annotation(
            text="3D rig warming up (needs 27 frames)…",
            showarrow=False,
            font=dict(size=13),
        )
    else:
        rig = np.asarray(rig, dtype=np.float32)
        conf = (
            np.ones(rig.shape[0], dtype=np.float32)
            if conf is None
            else np.asarray(conf, dtype=np.float32)
        )
        for a, b in H36M_BONES:
            if conf[a] < threshold or conf[b] < threshold:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=[float(rig[a, 0]), float(rig[b, 0])],
                    y=[float(rig[a, 2]), float(rig[b, 2])],
                    z=[float(-rig[a, 1]), float(-rig[b, 1])],
                    mode="lines",
                    line=dict(color=_BONE_COLOR, width=6),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        visible = conf >= threshold
        fig.add_trace(
            go.Scatter3d(
                x=rig[visible, 0].tolist(),
                y=rig[visible, 2].tolist(),
                z=(-rig[visible, 1]).tolist(),
                mode="markers",
                marker=dict(size=4, color=_JOINT_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
        ),
    )
    return fig


def rig_panel(snapshot) -> None:
    pose = snapshot.pose
    with stage_card(
        "2b · 3D rig (visualization only)",
        "ok" if pose.rig_3d is not None else "pending",
        fmt_ms(pose.lift_ms),
    ):
        st.plotly_chart(
            rig_figure(pose.rig_3d, pose.rig_conf),
            width="stretch",
            key="rig3d",  # constant: a changing key remounts and resets drag-rotation
        )
        st.caption(
            "MotionBERT-Lite lift. Angles are measured from the 2D keypoints, "
            "not from this rig."
        )
