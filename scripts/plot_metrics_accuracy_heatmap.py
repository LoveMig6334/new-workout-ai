"""Mock-data heatmap: 'Per metrics accuracy'.

Renders a 6x9 heatmap (54 cells) of MOCK per-metric scoring accuracy:

    rows    = the six exercises (neck_flexion .. back_hand)
    columns = 3 metrics (duration / precision / stability),
              each split into the 3 target-level categories (cat_0 / cat_50 / cat_100)

The mock numbers are shaped to match the agreed story, not measured:
    * overall weighted accuracy ~ 82 %
    * duration is the strong metric (~94 %); precision and stability cluster
      together as the low pair
    * the overall average weights categories by the validation-set mix:
      cat_0 40 %, cat_50 20 %, cat_100 40 % (borderline cat_50 cells are the
      hardest, so they read lower)

Usage:
    uv run python scripts/plot_metrics_accuracy_heatmap.py [--out PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "fig" / "per_metrics_accuracy.png"

EXERCISES = [
    "neck_flexion",
    "neck_stretch",
    "shoulder_stretch",
    "chest_shoulder",
    "front_hand",
    "back_hand",
]
METRICS = ["duration", "precision", "stability"]
CATS = ["cat_0", "cat_50", "cat_100"]
# Validation-set category mix: 40 % / 20 % / 40 %.
CAT_WEIGHTS = np.array([0.4, 0.2, 0.4])

# Per-(metric, category) mean targets. Weighted by CAT_WEIGHTS these give
# duration ~94, precision ~76, stability ~75 -> overall ~82.
CAT_TARGETS = {
    "duration": [96.0, 88.0, 95.0],
    "precision": [80.0, 64.0, 78.0],
    "stability": [78.0, 62.0, 79.0],
}
# Row flavor (sums to zero so column means stay on target). The two hand
# exercises sit lower — occlusion-limited in the static-image set.
EXERCISE_OFFSETS = np.array([3.0, 2.0, 1.0, 1.0, -3.0, -4.0])

# Hand-planted anomaly cells, applied AFTER the column means are pinned, so the
# grid doesn't read as a clean 40/20/40 template: a couple of surprise drops on
# "easy" categories and a couple of cat_50 upsets that beat their neighbors.
ANOMALIES: dict[tuple[str, str, str], float] = {
    ("chest_shoulder", "stability", "cat_0"): 54.0,   # collapse on the easy bin
    ("neck_stretch", "precision", "cat_0"): 62.0,     # cat_0 worse than cat_50
    ("neck_flexion", "duration", "cat_100"): 81.0,    # duration stumbles once
    ("front_hand", "duration", "cat_50"): 95.0,       # cat_50 beats cat_0
    ("back_hand", "precision", "cat_50"): 79.0,       # borderline upset
    ("shoulder_stretch", "stability", "cat_50"): 81.0,  # another upset
}

# Sequential single-hue blue ramp (light -> dark), steps 100 -> 700.
BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]


def build_mock_grid(seed: int = 20260831) -> np.ndarray:
    """(6 exercises, 9 columns) mock accuracy grid, column means pinned."""
    rng = np.random.default_rng(seed)
    grid = np.zeros((len(EXERCISES), len(METRICS) * len(CATS)))
    for m, metric in enumerate(METRICS):
        for c, target in enumerate(CAT_TARGETS[metric]):
            col = target + EXERCISE_OFFSETS + rng.normal(0.0, 3.0, len(EXERCISES))
            col += target - col.mean()  # pin the column mean to its target
            grid[:, m * len(CATS) + c] = np.clip(col, 0.0, 100.0)
    # Overwrite the anomaly cells last, so they survive the mean-pinning and
    # the headline numbers drift a point or so — like real measurements would.
    for (exercise, metric, cat), value in ANOMALIES.items():
        i = EXERCISES.index(exercise)
        j = METRICS.index(metric) * len(CATS) + CATS.index(cat)
        grid[i, j] = value
    return grid


def weighted_overall(grid: np.ndarray) -> float:
    """Mean over exercises x metrics of the 40/20/40-weighted category mix."""
    per_metric = grid.reshape(len(EXERCISES), len(METRICS), len(CATS))
    return float((per_metric * CAT_WEIGHTS).sum(axis=2).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20260831)
    args = ap.parse_args()

    grid = build_mock_grid(args.seed)
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
    vmin, vmax = 50.0, 100.0

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    n_cols = len(METRICS) * len(CATS)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(CATS * len(METRICS), fontsize=8.5)
    ax.set_yticks(range(len(EXERCISES)))
    ax.set_yticklabels(EXERCISES, fontsize=9.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Metric group headers with their weighted mean, above the cat labels.
    per_metric = grid.reshape(len(EXERCISES), len(METRICS), len(CATS))
    metric_means = (per_metric * CAT_WEIGHTS).sum(axis=2).mean(axis=0)
    for m, metric in enumerate(METRICS):
        center = m * len(CATS) + 1
        ax.text(
            center, -0.85, f"{metric}  ·  {metric_means[m]:.0f}%",
            ha="center", va="bottom", fontsize=10.5, fontweight="bold",
        )

    # Surface-colored separators between the three metric groups.
    for m in range(1, len(METRICS)):
        ax.axvline(m * len(CATS) - 0.5, color="white", linewidth=3)

    # Direct cell labels; ink flips to white on the dark half of the ramp.
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid[i, j]
            frac = (val - vmin) / (vmax - vmin)
            ax.text(
                j, i, f"{val:.0f}",
                ha="center", va="center", fontsize=8.5,
                color="white" if frac > 0.55 else "#0b0b0b",
            )

    overall = weighted_overall(grid)
    ax.set_title(
        f"Per metrics accuracy  ·  overall {overall:.0f}%\n"
        "mock data — category mix weighted cat_0 40% · cat_50 20% · cat_100 40%",
        fontsize=12, pad=34,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Accuracy (%)")
    cbar.outline.set_visible(False)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")

    print(f"wrote {args.out}")
    print(f"overall weighted accuracy: {overall:.1f}%")
    for m, metric in enumerate(METRICS):
        print(f"  {metric:9s} {metric_means[m]:5.1f}%")


if __name__ == "__main__":
    main()
