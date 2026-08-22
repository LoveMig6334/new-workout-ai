"""Static-image accuracy evaluation for the 2D-direct scoring pipeline.

No LLM, no TTS, no 3D rig. For each image we run Pose2D, build a PoseFrame from
the 2D keypoints, call `exercise.measure(frame)` in absolute-angle mode
(baseline=None — single stills have no calibration phase), and turn the measured
joint angles into a per-image 0-100 score using the precision component of the
hold rubric, rescaled to 100:

    score = 100 * (1 - mean_joint_severity)

where severity reuses the `rules_hold.score_frame` ramp (0 inside tolerance,
ramping to 1.0 at 2x tolerance, clamped). NaN / missing keypoints -> severity
1.0 -> that joint contributes 0.

The validation set is laid out as data/validation_set/<N>_cat_<M>/ where N is
the exercise (post) number and M is the quality band (100 correct / 50 partial /
0 wrong). See docs/superpowers/specs/2026-06-11-scoring-accuracy-eval-design.md.

Core functions are pure given a Pose2D instance passed in by the caller (the
notebook owns the heavy model). Image reads use OpenCV.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol, Sequence

import cv2
import numpy as np

from analysis.camera_view import classify_view
from analysis.types import PoseFrame
from calibration import BaselinePose, CalibrationError, calibrate_from_samples
from exercises.base import Exercise, TargetPose
from exercises import (
    BackHandStretchLeft,
    BackHandStretchRight,
    ChestShoulderStretch,
    FrontHandStretchLeft,
    FrontHandStretchRight,
    NeckFlexionStretch,
    NeckStretchLeft,
    NeckStretchRight,
    ShoulderStretchLeft,
    ShoulderStretchRight,
)


# Folder number N -> the exercise variant(s) scored for that post. For two-sided
# exercises we score against both and keep the higher score (a correct stretch on
# either side should score well; the folder name carries no side).
EXERCISES_BY_FOLDER: dict[int, tuple[Exercise, ...]] = {
    1: (NeckFlexionStretch(),),
    2: (NeckStretchLeft(), NeckStretchRight()),
    3: (ShoulderStretchLeft(), ShoulderStretchRight()),
    4: (ChestShoulderStretch(),),
    5: (FrontHandStretchLeft(), FrontHandStretchRight()),
    6: (BackHandStretchLeft(), BackHandStretchRight()),
}

EXERCISE_DISPLAY: dict[int, str] = {
    1: "neck_flexion_stretch",
    2: "neck_stretch",
    3: "shoulder_stretch",
    4: "chest_shoulder_stretch",
    5: "front_hand_stretch",
    6: "back_hand_stretch",
}

# Expected score band per quality label M.
EXPECTED_BANDS: dict[int, tuple[float, float]] = {
    100: (80.0, 100.0),
    50: (30.0, 70.0),
    0: (0.0, 20.0),
}

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_FOLDER_RE = re.compile(r"^(\d+)_cat_(\d+)$")


class _PoseModel(Protocol):
    def infer(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def expected_band(m: int) -> tuple[float, float]:
    """(lo, hi) expected score range for quality label M."""
    return EXPECTED_BANDS[m]


def in_band(score: float, m: int) -> bool:
    lo, hi = expected_band(m)
    return lo <= score <= hi


def joint_severity(target_deg: float, tolerance_deg: float, measured: float) -> float:
    """Continuous severity for one joint: 0 inside tolerance, ramping to 1.0 at
    2x tolerance (clamped). NaN -> 1.0. Mirrors rules_hold.score_frame, but
    returns the value even when in-target (where it is 0) so we can average."""
    if measured is None or math.isnan(measured):
        return 1.0
    deviation = abs(measured - target_deg)
    if deviation <= tolerance_deg:
        return 0.0
    return min(1.0, (deviation - tolerance_deg) / max(tolerance_deg, 1e-6))


def precision_score(target: TargetPose, measured: dict[str, float]) -> float:
    """Per-image 0-100 form score = 100 * (1 - mean joint severity)."""
    if not target.joints:
        return float("nan")
    sevs = [
        joint_severity(
            j.target_deg, j.tolerance_deg, measured.get(j.name, float("nan"))
        )
        for j in target.joints
    ]
    mean_sev = sum(sevs) / len(sevs)
    return 100.0 * (1.0 - mean_sev)


@dataclass
class VariantScore:
    exercise_name: str
    score: float
    measured: dict[str, float]


@dataclass
class ImageResult:
    path: Path
    folder: int  # N
    label: int  # M
    score: float  # best score across variants
    best_variant: str
    view: str
    n_valid_keypoints: int  # keypoints with score >= kp_conf
    variants: list[VariantScore] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def correct(self) -> bool:
        return in_band(self.score, self.label)


def _build_frame(img_bgr: np.ndarray, kps: np.ndarray, scores: np.ndarray) -> PoseFrame:
    return PoseFrame(
        timestamp=0.0,
        keypoints_2d=kps,
        scores=scores,
        frame_shape=img_bgr.shape[:2],
        keypoints_3d=None,
    )


def score_image(
    pose: _PoseModel,
    img_bgr: np.ndarray,
    exercises: Sequence[Exercise],
    *,
    baseline: Optional[BaselinePose] = None,
    kp_conf: float = 0.3,
) -> tuple[float, str, str, int, list[VariantScore]]:
    """Run pose + scoring for one image against one or more exercise variants.

    `baseline` (optional) is the per-exercise neutral pose; when provided,
    measures that read it return deltas-from-neutral (matches the live app).

    Returns (best_score, best_variant_name, view, n_valid_keypoints, variants).
    """
    kps, scores = pose.infer(img_bgr)
    frame = _build_frame(img_bgr, kps, scores)
    view = classify_view(kps, scores).value
    n_valid = int(np.sum(scores >= kp_conf))

    variants: list[VariantScore] = []
    for ex in exercises:
        measured = ex.measure(frame, baseline)
        s = precision_score(ex.target, measured)
        variants.append(VariantScore(ex.name, s, measured))

    # Best (max) score across variants; NaN scores sort last.
    best = max(
        variants,
        key=lambda v: v.score if not math.isnan(v.score) else -1.0,
    )
    return best.score, best.exercise_name, view, n_valid, variants


def score_image_file(
    pose: _PoseModel,
    path: Path,
    folder: int,
    label: int,
    *,
    baseline: Optional[BaselinePose] = None,
    kp_conf: float = 0.3,
) -> ImageResult:
    img = cv2.imread(str(path))
    if img is None:
        return ImageResult(
            path=path,
            folder=folder,
            label=label,
            score=float("nan"),
            best_variant="",
            view="unreadable",
            n_valid_keypoints=0,
            error="cv2.imread returned None",
        )
    exercises = EXERCISES_BY_FOLDER[folder]
    score, variant, view, n_valid, variants = score_image(
        pose, img, exercises, baseline=baseline, kp_conf=kp_conf
    )
    return ImageResult(
        path=path,
        folder=folder,
        label=label,
        score=score,
        best_variant=variant,
        view=view,
        n_valid_keypoints=n_valid,
        variants=variants,
    )


@dataclass
class FolderSummary:
    folder: int  # N
    label: int  # M
    exercise: str
    n_images: int
    mean_score: float
    min_score: float
    max_score: float
    band_lo: float
    band_hi: float
    n_in_band: int

    @property
    def band_accuracy(self) -> float:
        return self.n_in_band / self.n_images if self.n_images else float("nan")


@dataclass
class EvalSummary:
    folders: list[FolderSummary]
    results: list[ImageResult]

    @property
    def overall_band_accuracy(self) -> float:
        scored = [r for r in self.results if not math.isnan(r.score)]
        if not scored:
            return float("nan")
        return sum(1 for r in scored if r.correct) / len(scored)


def iter_image_paths(folder_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in folder_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


def parse_folder_name(name: str) -> Optional[tuple[int, int]]:
    """'3_cat_100' -> (3, 100); returns None for non-matching names."""
    m = _FOLDER_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def build_baseline(
    pose: _PoseModel, image_paths: Sequence[Path], *, min_clean_frames: int = 1
) -> BaselinePose:
    """Build a BaselinePose from one or more neutral-pose images.

    Runs Pose2D on each image and defers to `calibration.calibrate_from_samples`
    (min_clean_frames=1 by default, since a neutral reference is often a single
    photo). Raises CalibrationError if no image yields a clean neutral frame.
    """
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        kps, scores = pose.infer(img)
        samples.append((kps, scores))
    return calibrate_from_samples(samples, min_clean_frames=min_clean_frames)


def load_baselines(
    pose: _PoseModel, neutral_dir: Path, *, min_clean_frames: int = 1
) -> dict[int, BaselinePose]:
    """Discover per-exercise neutral references under `neutral_dir` and build a
    {N: BaselinePose} map.

    Accepts either `<N>_neutral.<ext>` single files or `<N>_neutral/` subdirs
    of frames (e.g. `2_neutral.jpg` or `2_neutral/*.jpg`). Exercises with no
    neutral reference, or whose reference is too occluded to calibrate, are
    simply omitted (those folders fall back to absolute-angle mode).
    """
    baselines: dict[int, BaselinePose] = {}
    if not neutral_dir.exists():
        return baselines
    for n in EXERCISES_BY_FOLDER:
        sub = neutral_dir / f"{n}_neutral"
        if sub.is_dir():
            paths = iter_image_paths(sub)
        else:
            paths = sorted(
                p
                for p in neutral_dir.iterdir()
                if p.is_file()
                and p.stem == f"{n}_neutral"
                and p.suffix.lower() in _IMAGE_EXTS
            )
        if not paths:
            continue
        try:
            baselines[n] = build_baseline(
                pose, paths, min_clean_frames=min_clean_frames
            )
        except CalibrationError:
            continue
    return baselines


def evaluate_folder(
    pose: _PoseModel,
    folder_dir: Path,
    *,
    baseline: Optional[BaselinePose] = None,
    kp_conf: float = 0.3,
) -> tuple[FolderSummary, list[ImageResult]]:
    parsed = parse_folder_name(folder_dir.name)
    if parsed is None:
        raise ValueError(f"not an N_cat_M folder: {folder_dir.name}")
    folder, label = parsed
    paths = iter_image_paths(folder_dir)
    results = [
        score_image_file(pose, p, folder, label, baseline=baseline, kp_conf=kp_conf)
        for p in paths
    ]
    scored = [r for r in results if not math.isnan(r.score)]
    scores = [r.score for r in scored]
    lo, hi = expected_band(label)
    summary = FolderSummary(
        folder=folder,
        label=label,
        exercise=EXERCISE_DISPLAY.get(folder, f"folder_{folder}"),
        n_images=len(scored),
        mean_score=float(np.mean(scores)) if scores else float("nan"),
        min_score=float(np.min(scores)) if scores else float("nan"),
        max_score=float(np.max(scores)) if scores else float("nan"),
        band_lo=lo,
        band_hi=hi,
        n_in_band=sum(1 for r in scored if r.correct),
    )
    return summary, results


def evaluate_validation_set(
    pose: _PoseModel,
    root: Path,
    *,
    folders: Optional[Iterable[int]] = None,
    baselines: Optional[dict[int, BaselinePose]] = None,
    kp_conf: float = 0.3,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> EvalSummary:
    """Walk every N_cat_M folder under `root` and score each image.

    `folders` optionally restricts to a subset of exercise numbers N.
    `baselines` optionally maps exercise N -> neutral BaselinePose (deltas mode);
    folders without an entry fall back to absolute-angle mode.
    `progress` is called with (folder_name, done, total) per folder if provided.
    """
    baselines = baselines or {}
    folder_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and parse_folder_name(d.name)),
        key=lambda d: parse_folder_name(d.name),  # type: ignore[arg-type]
    )
    if folders is not None:
        wanted = set(folders)
        folder_dirs = [
            d
            for d in folder_dirs
            if parse_folder_name(d.name)[0] in wanted  # type: ignore[index]
        ]

    summaries: list[FolderSummary] = []
    all_results: list[ImageResult] = []
    total = len(folder_dirs)
    for i, d in enumerate(folder_dirs, 1):
        n = parse_folder_name(d.name)[0]  # type: ignore[index]
        summ, results = evaluate_folder(
            pose, d, baseline=baselines.get(n), kp_conf=kp_conf
        )
        summaries.append(summ)
        all_results.extend(results)
        if progress is not None:
            progress(d.name, i, total)
    return EvalSummary(folders=summaries, results=all_results)


def results_to_records(results: Sequence[ImageResult]) -> list[dict]:
    """Flatten per-image results into plain dicts (for a DataFrame / CSV)."""
    records = []
    for r in results:
        rec = {
            "folder_N": r.folder,
            "label_M": r.label,
            "exercise": EXERCISE_DISPLAY.get(r.folder, ""),
            "image": r.path.name,
            "score": r.score,
            "best_variant": r.best_variant,
            "expected_lo": expected_band(r.label)[0],
            "expected_hi": expected_band(r.label)[1],
            "in_band": r.correct if not math.isnan(r.score) else False,
            "view": r.view,
            "n_valid_keypoints": r.n_valid_keypoints,
            "error": r.error or "",
        }
        records.append(rec)
    return records


def format_summary_table(summary: EvalSummary) -> str:
    """Plain-text per-folder table + overall accuracy line."""
    header = (
        f"{'folder':<11}{'exercise':<24}{'M':>4}{'n':>5}"
        f"{'mean':>8}{'min':>7}{'max':>7}{'band':>11}{'in-band':>9}"
    )
    lines = [header, "-" * len(header)]
    for s in sorted(summary.folders, key=lambda x: (x.folder, -x.label)):
        lines.append(
            f"{f'{s.folder}_cat_{s.label}':<11}{s.exercise:<24}{s.label:>4}{s.n_images:>5}"
            f"{s.mean_score:>8.1f}{s.min_score:>7.1f}{s.max_score:>7.1f}"
            f"{f'{s.band_lo:.0f}-{s.band_hi:.0f}':>11}"
            f"{f'{100 * s.band_accuracy:.0f}%':>9}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"overall band accuracy: {100 * summary.overall_band_accuracy:.1f}% "
        f"({sum(s.n_in_band for s in summary.folders)}/"
        f"{sum(s.n_images for s in summary.folders)} images in expected band)"
    )
    return "\n".join(lines)
