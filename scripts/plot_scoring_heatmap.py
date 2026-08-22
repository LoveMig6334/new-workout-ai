"""Plot a simple heatmap of mean scoring over the static-image validation set.

Reads data/validation_set/scoring_results.csv and renders a heatmap of the mean
`score` for each (exercise x target level label_M) cell into fig/.

Usage:
    uv run python scripts/plot_scoring_heatmap.py [--csv PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "validation_set" / "scoring_results.csv"
DEFAULT_OUT = ROOT / "fig" / "scoring_heatmap.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Pivot: rows = exercise, cols = target level (label_M), values = mean score.
    grid = df.pivot_table(
        index="exercise", columns="label_M", values="score", aggfunc="mean"
    )
    # Keep target levels in natural order (0, 50, 100).
    grid = grid.reindex(sorted(grid.columns), axis=1)
    counts = df.pivot_table(
        index="exercise", columns="label_M", values="score", aggfunc="count"
    ).reindex(index=grid.index, columns=grid.columns)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(grid.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels([f"target {c}" for c in grid.columns])
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels(grid.index)
    ax.set_xlabel("Target level (label_M)")
    ax.set_ylabel("Exercise")
    ax.set_title(
        "Mean form score by exercise x target level\n(static-image validation set)"
    )

    # Annotate each cell with mean score and sample count.
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid.values[i, j]
            n = counts.values[i, j]
            if np.isnan(val):
                continue
            ax.text(
                j,
                i,
                f"{val:.0f}\n(n={int(n)})",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean score (0-100)")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
