"""Pose downlink for the phone: keypoints mapped back to the uplinked frame,
plus the neck-stretch guide line (pure; no sockets)."""

import dataclasses
import json
import math

import numpy as np
import pytest

from analysis.angles import L_SHOULDER, NOSE, R_SHOULDER, head_lateral_tilt_2d
from engine.state import (
    CameraStage,
    EngineSnapshot,
    PoseStage,
    RoutineStage,
    ScoringStage,
)
from mobile.protocol import FrameHeader, dumps
from mobile.rig import (
    GOOD_FRACTION,
    engine_to_upright_norm,
    guide_level,
    neck_guide,
    pose_message,
    upright_size,
)


def _kps(nose=(500.0, 200.0), l_sh=(400.0, 400.0), r_sh=(600.0, 400.0)):
    k = np.zeros((17, 2), dtype=np.float32)
    k[NOSE], k[L_SHOULDER], k[R_SHOULDER] = nose, l_sh, r_sh
    return k


# ── geometry ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "w,h,rot,expected",
    [
        (960, 540, 0, (960, 540)),
        (960, 540, 90, (540, 960)),
        (960, 540, 180, (960, 540)),
        (960, 540, 270, (540, 960)),
    ],
)
def test_upright_size_swaps_on_quarter_turns(w, h, rot, expected):
    assert (
        upright_size(
            FrameHeader(seq=1, capture_ts_us=0, width=w, height=h, rotation=rot)
        )
        == expected
    )


def test_engine_to_upright_norm_undoes_the_pillarbox():
    # A 540x960 portrait frame letterboxed into 1280x720: scale 0.75, drawn
    # 405 px wide at x0 = (1280-405)//2 = 437.
    pts = np.array([[437.0, 0.0], [437.0 + 405.0, 720.0], [437.0 + 202.5, 360.0]])
    out = engine_to_upright_norm(pts, 540, 960, 1280, 720)
    np.testing.assert_allclose(out, [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]], atol=1e-6)


def test_engine_to_upright_norm_identity_when_sizes_match():
    pts = np.array([[0.0, 0.0], [640.0, 360.0]])
    np.testing.assert_allclose(
        engine_to_upright_norm(pts, 1280, 720, 1280, 720), [[0, 0], [0.5, 0.5]]
    )


# ── neck guide ─────────────────────────────────────────────────────────────────


def _tilt_of_tip(kps, tip):
    k = kps.copy()
    k[NOSE] = tip
    return head_lateral_tilt_2d(k)


@pytest.mark.parametrize(
    "target,baseline", [(-35.0, 0.0), (35.0, 0.0), (-35.0, 4.0), (30.0, -6.0)]
)
def test_guide_tip_measures_exactly_the_target(target, baseline):
    kps = _kps()
    g = neck_guide(
        kps, np.ones(17), target_deg=target, baseline_deg=baseline, tolerance_deg=8.0
    )
    # The guide is in absolute image terms: baseline-relative target + baseline.
    assert _tilt_of_tip(kps, g["tip"]) == pytest.approx(target + baseline, abs=1e-4)
    assert _tilt_of_tip(kps, g["lo"]) == pytest.approx(
        target + baseline - 8.0, abs=1e-4
    )
    assert _tilt_of_tip(kps, g["hi"]) == pytest.approx(
        target + baseline + 8.0, abs=1e-4
    )
    np.testing.assert_allclose(g["origin"], [500.0, 400.0])


def test_guide_length_follows_the_neck_and_is_mirror_safe():
    kps = _kps()
    g = neck_guide(
        kps, np.ones(17), target_deg=-35.0, baseline_deg=0.0, tolerance_deg=8.0
    )
    assert math.dist(g["origin"], g["tip"]) == pytest.approx(200.0, rel=1e-5)
    # Mirrored person (shoulders swapped in x): same measured angle at the tip.
    mirrored = _kps(nose=(500.0, 200.0), l_sh=(600.0, 400.0), r_sh=(400.0, 400.0))
    gm = neck_guide(
        mirrored, np.ones(17), target_deg=-35.0, baseline_deg=0.0, tolerance_deg=8.0
    )
    assert _tilt_of_tip(mirrored, gm["tip"]) == pytest.approx(-35.0, abs=1e-4)
    assert gm["tip"][0] == pytest.approx(1000.0 - g["tip"][0], abs=1e-3)


def test_guide_without_a_nose_uses_the_shoulder_width():
    scores = np.ones(17)
    scores[NOSE] = 0.1
    g = neck_guide(
        _kps(), scores, target_deg=-35.0, baseline_deg=None, tolerance_deg=8.0
    )
    assert math.dist(g["origin"], g["tip"]) == pytest.approx(0.9 * 200.0, rel=1e-5)


def test_no_guide_without_shoulders_or_target():
    scores = np.ones(17)
    scores[L_SHOULDER] = 0.1
    assert neck_guide(_kps(), scores, -35.0, 0.0, 8.0) is None
    assert neck_guide(_kps(), np.ones(17), None, 0.0, 8.0) is None
    assert (
        neck_guide(
            _kps(l_sh=(500.0, 400.0), r_sh=(500.0, 400.0)), np.ones(17), -35.0, 0.0, 8.0
        )
        is None
    )


# ── accuracy grading: green on the line, yellow in tolerance, red outside ─────


@pytest.mark.parametrize(
    "measured,level",
    [
        (-35.0, "good"),
        (-30.0, "good"),  # |err| = 5 = half the tolerance: still on the line
        (-40.0, "good"),
        (-29.9, "near"),
        (-25.0, "near"),  # |err| = 10 = tolerance edge: still in tolerance
        (-45.0, "near"),
        (-24.9, "off"),
        (-46.0, "off"),
        (0.0, "off"),
        (35.0, "off"),  # tilted to the wrong side
        (float("nan"), "off"),
        (None, "off"),
    ],
)
def test_guide_level_bands_for_a_35_degree_target_with_10_tolerance(measured, level):
    assert GOOD_FRACTION == 0.5
    assert guide_level(measured, -35.0, 10.0) == level


def test_guide_level_is_symmetric_for_the_right_side():
    assert guide_level(33.0, 35.0, 10.0) == "good"
    assert guide_level(27.0, 35.0, 10.0) == "near"
    assert guide_level(22.0, 35.0, 10.0) == "off"
    assert guide_level(10.0, None, 10.0) == "off"


@pytest.mark.parametrize("baseline", [0.0, 4.0, None])
def test_guide_grades_the_measurement_and_draws_the_current_head_line(baseline):
    kps = _kps()
    g = neck_guide(kps, np.ones(17), -35.0, baseline, 10.0, measured_deg=-28.0)
    off = baseline or 0.0
    assert g["level"] == "near" and g["error_deg"] == pytest.approx(7.0)
    # `current` measures what the engine measured (absolute = relative + baseline)
    assert _tilt_of_tip(kps, g["current"]) == pytest.approx(-28.0 + off, abs=1e-4)
    assert _tilt_of_tip(kps, g["good_lo"]) == pytest.approx(-40.0 + off, abs=1e-4)
    assert _tilt_of_tip(kps, g["good_hi"]) == pytest.approx(-30.0 + off, abs=1e-4)
    assert math.dist(g["origin"], g["current"]) == pytest.approx(
        math.dist(g["origin"], g["tip"])
    )


def test_guide_without_a_measurement_is_off_with_no_current_line():
    g = neck_guide(_kps(), np.ones(17), -35.0, 0.0, 10.0)
    assert g["level"] == "off" and g["current"] is None and g["error_deg"] is None
    g = neck_guide(_kps(), np.ones(17), -35.0, 0.0, 10.0, measured_deg=float("nan"))
    assert g["level"] == "off" and g["current"] is None


# ── pose message ───────────────────────────────────────────────────────────────


def _snap(
    phase="hold",
    exercise="neck_stretch_left",
    ok=True,
    target: float | None = -35.0,
    measured: float = float("nan"),
):
    kps = _kps()
    return EngineSnapshot(
        status="running",
        camera=CameraStage(frame_w=1000, frame_h=1000),
        pose=PoseStage(
            ok=ok, keypoints=kps if ok else None, scores=np.ones(17) if ok else None
        ),
        scoring=ScoringStage(
            exercise_name=exercise,
            target_deg=target,
            measured_deg=measured,
            tolerance_deg=8.0,
            baseline_tilt_deg=2.0,
            in_target=True,
        ),
        routine=RoutineStage(phase=phase),
        seq=7,
    )


_SQUARE = FrameHeader(seq=1, capture_ts_us=0, width=1000, height=1000, rotation=0)


def test_pose_message_is_strict_json_in_uplink_space():
    msg = pose_message(_snap(), _SQUARE)
    json.loads(dumps(msg))
    assert msg["t"] == "pose" and msg["space"] == "upright_norm" and msg["seq"] == 7
    assert len(msg["kps"]) == 17 and len(msg["scores"]) == 17
    assert msg["kps"][NOSE] == pytest.approx([0.5, 0.2])
    g = msg["guide"]
    assert g["in_target"] is True and g["tolerance_deg"] == 8.0
    assert set(g) >= {"origin", "tip", "lo", "hi", "good_lo", "good_hi", "current"}
    assert g["origin"] == pytest.approx([0.5, 0.4])
    assert g["level"] == "off" and g["current"] is None and g["error_deg"] is None
    assert g["good_deg"] == 4.0 and g["target_deg"] == -35.0


@pytest.mark.parametrize(
    "measured,level", [(-36.0, "good"), (-29.0, "near"), (-20.0, "off")]
)
def test_pose_message_carries_the_accuracy_level(measured, level):
    msg = pose_message(_snap(measured=measured), _SQUARE)
    json.loads(dumps(msg))
    g = msg["guide"]
    assert g["level"] == level
    assert g["error_deg"] == pytest.approx(measured + 35.0)
    assert len(g["current"]) == 2 and all(0.0 <= v <= 1.0 for v in g["current"])


def test_countdown_guide_is_neutral_and_only_the_hold_is_graded():
    countdown = pose_message(_snap(phase="countdown", measured=-35.0), _SQUARE)
    assert countdown["guide"]["level"] == "neutral"
    assert countdown["guide"]["current"] is not None  # still drawn, just white
    hold = pose_message(_snap(phase="hold", measured=-35.0), _SQUARE)
    assert hold["guide"]["level"] == "good"


def test_pose_message_guide_only_for_neck_stretch_during_countdown_and_hold():
    assert pose_message(_snap(phase="countdown"), _SQUARE)["guide"] is not None
    assert pose_message(_snap(phase="positioning"), _SQUARE)["guide"] is None
    assert pose_message(_snap(phase="transition"), _SQUARE)["guide"] is None
    assert pose_message(_snap(exercise="chest_shoulder"), _SQUARE)["guide"] is None
    assert pose_message(_snap(target=None), _SQUARE)["guide"] is None


def test_no_pose_message_without_a_pose_or_a_frame():
    assert pose_message(_snap(ok=False), _SQUARE) is None
    assert pose_message(_snap(), None) is None


def test_nan_keypoints_become_null():
    snap = _snap()
    snap.pose.keypoints[3] = np.nan
    msg = pose_message(snap, _SQUARE)
    json.loads(dumps(msg))
    assert msg["kps"][3] is None


# ── guide bands follow the smoothstep scoring curve when the engine sends it ──
# green = the dead zone (x1.0), yellow = still earning >= x0.5 (the curve's
# midpoint, (dead_zone + max_error) / 2), red beyond. Neck stretch: 5° / 15°.


@pytest.mark.parametrize(
    "measured,level",
    [
        (-35.0, "good"),
        (-30.0, "good"),  # |err| = 5 = dead zone: x1.0
        (-29.9, "near"),
        (-20.0, "near"),  # |err| = 15: x0.5, the curve's midpoint
        (-50.0, "near"),
        (-19.9, "off"),
        (-50.1, "off"),
        (float("nan"), "off"),
    ],
)
def test_guide_level_follows_the_scoring_curve(measured, level):
    got = guide_level(measured, -35.0, 10.0, dead_zone_deg=5.0, max_error_deg=25.0)
    assert got == level


def test_guide_wedges_follow_the_scoring_curve():
    kps = _kps()
    g = neck_guide(
        kps,
        np.ones(17),
        target_deg=-35.0,
        baseline_deg=0.0,
        tolerance_deg=10.0,
        dead_zone_deg=5.0,
        max_error_deg=25.0,
    )
    assert _tilt_of_tip(kps, g["good_lo"]) == pytest.approx(-40.0, abs=1e-4)
    assert _tilt_of_tip(kps, g["good_hi"]) == pytest.approx(-30.0, abs=1e-4)
    assert _tilt_of_tip(kps, g["lo"]) == pytest.approx(-50.0, abs=1e-4)
    assert _tilt_of_tip(kps, g["hi"]) == pytest.approx(-20.0, abs=1e-4)


def test_pose_message_sends_curve_bands_when_the_engine_publishes_them():
    snap = _snap(measured=-21.0)
    snap = dataclasses.replace(
        snap,
        scoring=dataclasses.replace(
            snap.scoring, tolerance_deg=10.0, dead_zone_deg=5.0, max_error_deg=25.0
        ),
    )
    g = pose_message(snap, _SQUARE)["guide"]
    assert g["good_deg"] == 5.0 and g["near_deg"] == 15.0
    assert g["level"] == "near"  # 14° off: red under the old ±10° bands
