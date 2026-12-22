import math

import pytest

from analysis.rules_hold import (
    MIN_VALID_RATIO,
    HoldAccumulator,
    frame_multiplier,
    score_hold,
    score_frame,
    smoothstep_multiplier,
)
from analysis.types import HoldAnalysis
from exercises.base import JointTarget, TargetPose


TP = TargetPose(
    joints=(
        JointTarget("a", target_deg=30.0, tolerance_deg=5.0, detail_th="adjust a"),
        JointTarget("b", target_deg=10.0, tolerance_deg=3.0, detail_th="adjust b"),
    )
)


def test_score_frame_in_target_when_all_joints_within_tolerance():
    in_target, violations = score_frame(TP, {"a": 28.0, "b": 11.0})
    assert in_target is True
    assert violations == []


def test_score_frame_out_of_target_when_one_joint_outside():
    in_target, violations = score_frame(TP, {"a": 28.0, "b": 20.0})
    assert in_target is False
    assert len(violations) == 1
    assert violations[0].name == "b"
    assert violations[0].detail_th == "adjust b"
    assert 0.0 < violations[0].severity <= 1.0


def test_score_frame_nan_is_out_of_target():
    in_target, violations = score_frame(TP, {"a": float("nan"), "b": 10.0})
    assert in_target is False
    assert any(v.name == "a" for v in violations)


def test_score_frame_missing_joint_is_out_of_target():
    in_target, violations = score_frame(TP, {"a": 30.0})
    assert in_target is False
    assert any(v.name == "b" for v in violations)


# ---- Smoothstep scoring multiplier ----------------------------------------
# multiplier(e) = 1 - smoothstep((e - dead_zone) / (max_error - dead_zone)),
# smoothstep(x) = 3x^2 - 2x^3, x clamped to [0, 1].


@pytest.mark.parametrize("error", [0.0, 2.5, 5.0])
def test_multiplier_is_full_inside_the_dead_zone(error):
    assert smoothstep_multiplier(error, dead_zone=5.0, max_error=25.0) == 1.0


@pytest.mark.parametrize("error", [25.0, 30.0, 90.0])
def test_multiplier_is_exactly_zero_at_and_beyond_max_error(error):
    assert smoothstep_multiplier(error, dead_zone=5.0, max_error=25.0) == 0.0


@pytest.mark.parametrize(
    "error, expected",
    [(10.0, 0.84375), (15.0, 0.5), (20.0, 0.15625)],
)
def test_multiplier_follows_the_smoothstep_curve(error, expected):
    got = smoothstep_multiplier(error, dead_zone=5.0, max_error=25.0)
    assert got == pytest.approx(expected)


def test_multiplier_uses_absolute_error():
    assert smoothstep_multiplier(-15.0, 5.0, 25.0) == pytest.approx(0.5)


def test_multiplier_decreases_monotonically():
    values = [smoothstep_multiplier(e / 2, 5.0, 25.0) for e in range(0, 61)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_multiplier_of_nan_is_nan():
    assert math.isnan(smoothstep_multiplier(float("nan"), 5.0, 25.0))


def test_joint_target_derives_curve_bounds_from_tolerance_by_default():
    j = JointTarget("a", target_deg=30.0, tolerance_deg=4.0, detail_th="")
    assert j.dead_zone == pytest.approx(2.0)
    assert j.max_error == pytest.approx(10.0)


def test_joint_target_explicit_curve_bounds_win():
    j = JointTarget("a", 30.0, 4.0, "", dead_zone_deg=1.0, max_error_deg=40.0)
    assert (j.dead_zone, j.max_error) == (1.0, 40.0)


def test_frame_multiplier_is_the_mean_over_joints():
    tp = TargetPose(
        joints=(
            JointTarget("a", 0.0, 10.0, "", dead_zone_deg=5.0, max_error_deg=25.0),
            JointTarget("b", 0.0, 10.0, "", dead_zone_deg=5.0, max_error_deg=25.0),
        )
    )
    assert frame_multiplier(tp, {"a": 0.0, "b": 15.0}) == pytest.approx(0.75)


def test_frame_multiplier_is_relative_to_the_joint_target():
    tp = TargetPose(
        joints=(
            JointTarget("a", -35.0, 10.0, "", dead_zone_deg=5.0, max_error_deg=25.0),
        )
    )
    assert frame_multiplier(tp, {"a": -50.0}) == pytest.approx(0.5)


@pytest.mark.parametrize("measured", [{"a": float("nan"), "b": 10.0}, {"a": 30.0}])
def test_frame_multiplier_is_nan_when_any_joint_is_unmeasured(measured):
    assert math.isnan(frame_multiplier(TP, measured))


# ---- HoldAccumulator: time-weighted mean of the multiplier over a hold ----


def test_accumulator_mean_is_time_weighted():
    acc = HoldAccumulator(grace_s=0.0)
    acc.add(1.0, 1.0)
    acc.add(3.0, 0.5)
    assert acc.mean == pytest.approx((1.0 * 1.0 + 3.0 * 0.5) / 4.0)


def test_accumulator_ignores_frames_until_the_user_reaches_the_pose():
    acc = HoldAccumulator(grace_s=3.0, start_threshold=0.5)
    acc.add(0.5, 0.0)  # still moving into the stretch
    acc.add(0.5, 0.2)
    assert not acc.scoring
    acc.add(0.5, 0.9)  # reached the pose -> scoring starts with this frame
    acc.add(0.5, 0.7)
    assert acc.scoring
    assert acc.mean == pytest.approx(0.8)
    assert acc.window_s == pytest.approx(1.0)


def test_accumulator_grace_period_expires_even_if_pose_never_reached():
    acc = HoldAccumulator(grace_s=1.0, start_threshold=0.5)
    acc.add(0.5, 0.0)
    acc.add(0.5, 0.0)  # grace ends here
    acc.add(0.5, 0.1)
    assert acc.scoring
    assert acc.mean == pytest.approx(0.05)


def test_accumulator_excludes_unmeasured_frames_from_the_mean():
    acc = HoldAccumulator(grace_s=0.0)
    acc.add(1.0, 1.0)
    acc.add(1.0, float("nan"))
    assert acc.mean == pytest.approx(1.0)
    assert acc.valid_ratio == pytest.approx(0.5)


def test_accumulator_with_no_scored_time_is_zero_and_invalid():
    acc = HoldAccumulator(grace_s=3.0)
    acc.add(0.2, 0.0)
    assert acc.mean == 0.0
    assert acc.valid_ratio == 0.0


# ---- score_hold: one 0..100 number from the mean multiplier ----


def test_score_hold_is_100_times_the_mean_multiplier():
    acc = HoldAccumulator(grace_s=0.0)
    acc.add(1.0, 1.0)
    acc.add(1.0, 0.5)
    a = score_hold(
        "x",
        TP,
        acc,
        in_target_ms=1000,
        drift_count=1,
        max_severity_seen={"a": 0.0, "b": 0.0},
    )
    assert isinstance(a, HoldAnalysis)
    assert a.score == 75
    assert a.mean_multiplier == pytest.approx(0.75)
    assert a.in_target_ms == 1000 and a.drift_count == 1
    assert a.measurable is True


def test_score_hold_flags_a_set_with_too_few_valid_frames():
    acc = HoldAccumulator(grace_s=0.0)
    acc.add(1.0, 1.0)
    acc.add(3.0, float("nan"))
    a = score_hold("x", TP, acc, 0, 0, {"a": 0.0, "b": 0.0})
    assert a.valid_ratio == pytest.approx(0.25)
    assert a.valid_ratio < MIN_VALID_RATIO
    assert a.measurable is False


def test_score_hold_keeps_worst_violations_for_the_coach():
    acc = HoldAccumulator(grace_s=0.0)
    acc.add(1.0, 0.5)
    a = score_hold("x", TP, acc, 0, 0, {"a": 0.6, "b": 0.01})
    assert [v.name for v in a.violations] == ["a"]
    assert a.violations[0].detail_th == "adjust a"
