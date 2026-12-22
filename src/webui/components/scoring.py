"""Step 4: the measured angle and the rule-based score.

This is the panel that makes the rule base legible: a gauge showing the measured
head tilt against its tolerance band, the live violations with their Thai hints,
and the set score: 100x the time-weighted mean of the per-frame smoothstep
multiplier (`analysis.rules_hold`), next to this frame's multiplier.
"""

from __future__ import annotations

import math

import plotly.graph_objects as go
import streamlit as st

from webui.components.stage_card import stage_card
from webui.format import fmt_deg, severity_bar

_IN_BAND = "rgba(76, 201, 176, 0.45)"
_NEAR_BAND = "rgba(240, 180, 60, 0.25)"


def tilt_gauge(
    measured: float, target: float, tolerance: float, height: int = 220
) -> go.Figure:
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
        height=int(height),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def score_line(live_score: int, live_multiplier: float) -> str:
    """Set score so far and this frame's multiplier, e.g.
    `คะแนนเซ็ต 76/100 · ตัวคูณตอนนี้ ×0.84` (— when the frame isn't scored)."""
    mult = "—" if math.isnan(live_multiplier) else f"×{live_multiplier:.2f}"
    return f"คะแนนเซ็ต {int(live_score)}/100 · ตัวคูณตอนนี้ {mult}"


def violations_line(violations) -> str:
    return " · ".join(
        f"`{severity_bar(v.severity, 5)}` {v.detail_th}" for v in violations
    )


def measurement_line(s) -> str:
    """The live measurement, one line: the tilt as *detected* in the frame and,
    once a baseline exists, the *vs neutral* delta the rules actually score
    (the two coincide until calibration), then the target band and baseline."""
    tol = s.tolerance_deg if s.tolerance_deg is not None else 10.0
    parts = [f"tilt (2D) · detected {fmt_deg(s.raw_tilt_deg)}"]
    if s.baseline_tilt_deg is not None:
        parts.append(f"vs neutral {fmt_deg(s.measured_deg)}")
    parts.append(f"target {fmt_deg(s.target_deg)} ±{tol:.0f}°")
    parts.append(f"baseline {fmt_deg(s.baseline_tilt_deg)}")
    if s.violations:
        parts.append(violations_line(s.violations))
    return " · ".join(parts)


def target_state_line(in_target: bool, phase: str) -> str:
    """Pass/fail only means something during a hold; outside it the panel is
    measuring live but not scoring, and says so instead of a permanent 🟠."""
    if phase != "hold":
        return "⚪ **วัดมุมแบบเรียลไทม์** · ยังไม่ได้ให้คะแนน"
    return "🟢 **อยู่ในช่วงเป้าหมาย**" if in_target else "🟠 **ยังไม่เข้าเป้าหมาย**"


def scoring_panel(snapshot, height: int = 220) -> None:
    s = snapshot.scoring
    phase = snapshot.routine.phase
    status = "ok" if s.in_target else ("warn" if phase == "hold" else "pending")
    with stage_card("4 · Angle measurement", status, f"{s.live_score}/100"):
        tol = s.tolerance_deg if s.tolerance_deg is not None else 10.0
        left, right = st.columns([1.0, 1.15])
        with left:
            st.plotly_chart(
                tilt_gauge(
                    s.measured_deg,
                    s.target_deg if s.target_deg is not None else 0.0,
                    tol,
                    height=height,
                ),
                width="stretch",
                key="gauge",
            )
        with right:
            st.markdown(target_state_line(s.in_target, phase))
            st.progress(
                min(1.0, s.live_score / 100),
                text=score_line(s.live_score, s.live_multiplier),
            )
            st.caption(
                f"in-target {s.in_target_ms / 1000:.1f}s · drifts {s.drift_count} "
                f"· set {s.set_index + 1}"
                + (
                    " · sets " + "/".join(str(v) for v in s.set_scores)
                    if s.set_scores
                    else ""
                )
            )
        st.caption(measurement_line(s))
