from exercises import EXERCISES

EXPECTED_KEYS = {
    "neck_stretch_left",
    "neck_stretch_right",
    "shoulder_stretch_left",
    "shoulder_stretch_right",
    "chest_shoulder_stretch",
    "front_hand_stretch_left",
    "front_hand_stretch_right",
    "back_hand_stretch_left",
    "back_hand_stretch_right",
    "neck_flexion_stretch",
}


def test_registry_contains_all_office_syndrome_exercises():
    assert EXPECTED_KEYS.issubset(set(EXERCISES.keys()))


def test_every_exercise_has_required_attrs():
    for key, ex in EXERCISES.items():
        assert ex.name == key, f"key/name mismatch for {key}"
        assert ex.display_th, f"{key} missing display_th"
        assert ex.target.joints, f"{key} has no target joints"
        assert ex.prompt.live, f"{key} missing live prompt"
        assert ex.prompt.summary, f"{key} missing summary prompt"


def test_measure_returns_every_declared_joint_name():
    """Each exercise's measure() must return a value for every declared joint
    (NaN is allowed) so score_frame never sees an undeclared/missing key."""
    import numpy as np
    from analysis.types import PoseFrame

    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.ones(17, dtype=np.float32)
    frame = PoseFrame(
        timestamp=0.0,
        keypoints_2d=kps,
        scores=scores,
        frame_shape=(720, 1280),
        keypoints_3d=None,
    )
    for key, ex in EXERCISES.items():
        measured = ex.measure(frame)
        declared = {j.name for j in ex.target.joints}
        assert declared.issubset(set(measured.keys())), f"{key} missing a joint"
