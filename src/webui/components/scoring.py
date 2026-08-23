"""Component 3: the measured angle and the rule-based score.

This is the panel that makes the rule base legible: a gauge showing the measured
head tilt against its tolerance band, the live violations with their Thai hints,
and the 100-point budget broken into its three components.
"""

from __future__ import annotations

import math

import plotly.graph_objects as go
import streamlit as st

from webui.components.stage_card import stage_card
from webui.format import fmt_deg, severity_bar

_BUDGET = (
    ("duration", "ระยะเวลา", 50),
    ("precision", "ความแม่นยำ", 30),
    ("stability", "ความนิ่ง", 20),
)
_IN_BAND = "rgba(76, 201, 176, 0.45)"
_NEAR_BAND = "rgba(240, 180, 60, 0.25)"


def tilt_gauge(measured: float, target: float, tolerance: float) -> go.Figure:
    lo, hi = target - 3 * tolerance, target + 3 * tolerance
    is_nan = measured is None or (isinstance(measured, float) and math.isnan(measured))
    value = target if is_nan else float(measured)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number=dict(suffix="°"),
            gauge=dict(
                axis=dict(range=[lo, hi]),
                bar=dict(color="#e0e0e0", thickness=0.25),
                steps=[
                    dict(
                        range=[target - 2 * tolerance, target + 2 * tolerance],
                        color=_NEAR_BAND,
                    ),
                    dict(
                        range=[target - tolerance, target + tolerance], color=_IN_BAND
                    ),
                ],
                threshold=dict(
                    line=dict(color="#ff6b6b", width=3), thickness=0.85, value=target
                ),
            ),
        )
    )
    if is_nan:
        fig.add_annotation(
            text="no measurement (keypoints missing)", showarrow=False, y=-0.15
        )
    fig.update_layout(
        height=220,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def score_rows(components: dict) -> list[tuple[str, int, int]]:
    return [
        (label, int(components.get(key, 0)), budget) for key, label, budget in _BUDGET
    ]


def scoring_panel(snapshot) -> None:
    s = snapshot.scoring
    status = "ok" if s.in_target else ("warn" if s.side else "pending")
    with stage_card(
        "3 · Angle measurement + rule-based scoring",
        status,
        f"{s.live_score}/100",
    ):
        tol = s.tolerance_deg if s.tolerance_deg is not None else 10.0
        left, right = st.columns([1.2, 1.0])
        with left:
            st.plotly_chart(
                tilt_gauge(
                    s.measured_deg,
                    s.target_deg if s.target_deg is not None else 0.0,
                    tol,
                ),
                width="stretch",
                key="gauge",
            )
            st.caption(
                f"head_lateral_tilt (2D-direct) · target {fmt_deg(s.target_deg)} "
                f"±{tol:.0f}° · neutral baseline "
                f"{fmt_deg(s.baseline_tilt_deg)}"
            )
        with right:
            st.markdown(
                "🟢 **อยู่ในช่วงเป้าหมาย**" if s.in_target else "🟠 **ยังไม่เข้าเป้าหมาย**"
            )
            for label, points, budget in score_rows(s.live_components):
                st.progress(points / budget, text=f"{label} {points}/{budget}")
            st.caption(
                f"in-target {s.in_target_ms / 1000:.1f}s · drifts {s.drift_count} "
                f"· set {s.set_index + 1}"
            )
            if s.violations:
                st.markdown("**ข้อสังเกต**")
                for v in s.violations:
                    st.markdown(f"`{severity_bar(v.severity)}` {v.detail_th}")
            if s.set_scores:
                st.markdown(
                    "**คะแนนแต่ละเซ็ต**  "
                    + " · ".join(
                        f"{i + 1}: **{v}**" for i, v in enumerate(s.set_scores)
                    )
                )
