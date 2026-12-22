"""Figures for the smoothstep hold-scoring mechanic, written into fig/.

Every curve is computed by calling the real scorer (`analysis.rules_hold`) with
the real neck-stretch targets (`exercises.neck_stretch`), so the figures cannot
drift from the code. Only fig 15c's head-tilt trace is synthetic (an
illustrative 25 s hold); its multiplier and score still come from
`frame_multiplier` + `HoldAccumulator`, exactly as `PipelineEngine._loop` runs them.

    uv run python scripts/plot_scoring_curve.py [--out-dir fig]

Writes:
    15_smoothstep_curve.png        multiplier vs |error| (dead zone, E_max, sample points)
    15b_smoothstep_tilt_windows.png multiplier vs measured tilt for the left/right sets
    15c_hold_score_example.png     one hold: tilt trace -> per-frame multiplier -> set score
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.rules_hold import (  # noqa: E402
    HoldAccumulator,
    frame_multiplier,
    score_hold,
    smoothstep_multiplier,
)
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight  # noqa: E402

# Reference palette (dataviz skill, validated light-mode slots 1-2) + text inks.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e4e3df"
GOOD_GREEN, CRITICAL_RED = "#0ca30c", "#d03b3b"  # dataviz status palette
FPS = 30.0

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.labelsize": 14,
        "axes.labelweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
    }
)


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _fit_in_bands(fig, ax, texts, bands, pad_frac=0.03, min_size=8.0) -> None:
    """Shrink `texts` to one shared font size at which each fits inside its
    x-band (data coords) with `pad_frac` of the band width spare on each side."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    size = texts[0].get_fontsize()
    while size > min_size:
        fits = True
        for t, (x0, x1) in zip(texts, bands):
            t.set_fontsize(size)
            (px0, _), (px1, _) = ax.transData.transform([(x0, 0), (x1, 0)])
            room = (px1 - px0) * (1 - 2 * pad_frac)
            if t.get_window_extent(renderer).width > room:
                fits = False
        if fits:
            return
        size -= 0.5
    for t in texts:
        t.set_fontsize(min_size)


def fig15_curve(out_dir: Path) -> Path:
    j = NeckStretchLeft().target.joints[0]
    d, emax = j.dead_zone, j.max_error
    e = np.linspace(0, emax + 10, 600)
    m = [smoothstep_multiplier(float(x), d, emax) for x in e]

    xmax = emax + 5
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    # Correct zone (x1.0) in status-good green; zero zone past E_max in
    # status-critical red. Labels stay in ink, the fill carries the meaning.
    ax.axvspan(0, d, color=GOOD_GREEN, alpha=0.18, lw=0)
    ax.axvspan(emax, xmax, color=CRITICAL_RED, alpha=0.14, lw=0)
    ax.axvline(emax, color=CRITICAL_RED, lw=2)
    zone_labels = [
        ax.text(
            x,
            0.5,
            label,
            ha="center",
            va="center",
            color=INK,
            fontsize=20,
            fontweight="bold",
            linespacing=2.0,
        )
        for x, label in (
            (d / 2, f"Correct zone\n≤ {d:.0f}° → ×1.0"),
            ((emax + xmax) / 2, f"Wrong zone\n≥ {emax:.0f}° → ×0"),
        )
    ]
    ax.plot(e, m, color=BLUE, lw=3)

    for x in (10.0, 15.0, 20.0):
        y = smoothstep_multiplier(x, d, emax)
        ax.plot([x], [y], "o", ms=13, color=BLUE, mec="white", mew=2, zorder=3)
        ax.annotate(
            f"{x:.0f}° → ×{y:.2f}",
            (x, y),
            xytext=(10, 6),
            textcoords="offset points",
            color=INK,
            fontsize=17,
        )

    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.03, 1.08)
    ax.tick_params(labelsize=17)
    ax.set_xlabel("Error angle (°)", fontsize=20)
    ax.set_ylabel("Score multiplier", fontsize=20)
    ax.set_title("Smoothstep Scoring Curve", fontsize=24)
    _fit_in_bands(fig, ax, zone_labels, [(0, d), (emax, xmax)])
    ax.text(
        0.99,
        -0.25,
        r"$x = \mathrm{clamp}\left(\frac{|e| - %g}{%g - %g}, 0, 1\right)$,   "
        r"$m = 1 - (3x^2 - 2x^3)$" % (d, emax, d),
        transform=ax.transAxes,
        ha="right",
        color=INK_2,
        fontsize=16,
    )
    return _save(fig, out_dir, "15_smoothstep_curve.png")


def fig15b_tilt_windows(out_dir: Path) -> Path:
    tilt = np.linspace(-75, 75, 1201)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for ex, color, side in (
        (NeckStretchLeft(), BLUE, "left set"),
        (NeckStretchRight(), ORANGE, "right set"),
    ):
        j = ex.target.joints[0]
        m = [frame_multiplier(ex.target, {j.name: float(t)}) for t in tilt]
        ax.plot(tilt, m, color=color, label=f"{side} (target {j.target_deg:+.0f}°)")
        ax.axvline(j.target_deg, color=color, ls="--", lw=1, alpha=0.6)
        ax.text(
            j.target_deg,
            1.05,
            f"{side}\n{j.target_deg:+.0f}°",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=9,
        )
    ax.axvline(0, color=MUTED, lw=1)
    ax.text(
        0,
        0.3,
        "neutral\n(calibrated)",
        ha="center",
        color=INK_2,
        fontsize=9,
        bbox=dict(fc="white", ec="none", pad=1),
    )
    ax.set_xlim(-75, 75)
    ax.set_ylim(-0.03, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Head tilt angle (°)   − left / + right")
    ax.set_ylabel("Score multiplier")
    ax.set_title("Scoring Window per Side")
    ax.legend(
        loc="upper center",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        labelcolor=INK,
        fontsize=9,
    )
    return _save(fig, out_dir, "15b_smoothstep_tilt_windows.png")


def _synthetic_left_hold(hold_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Illustrative left-side hold: the user reacts to the start cue, tilts into
    the stretch, drifts once, briefly loses tracking, and recovers."""
    rng = np.random.default_rng(7)
    t = np.arange(0, hold_s, 1 / FPS)
    tilt = np.zeros_like(t)
    tilt[t < 0.8] = 0.0
    ramp = (t >= 0.8) & (t < 2.6)
    tilt[ramp] = -36.0 * (t[ramp] - 0.8) / 1.8
    tilt[t >= 2.6] = -36.0
    drift = (t >= 11.0) & (t < 14.5)  # head eases back toward neutral, then returns
    tilt[drift] = -36.0 + 19.0 * np.sin(np.pi * (t[drift] - 11.0) / 3.5)
    tilt = tilt + rng.normal(0, 1.2, t.size)
    tilt[(t >= 18.0) & (t < 18.8)] = np.nan  # keypoints lost (low confidence)
    return t, tilt


def fig15c_hold_example(out_dir: Path) -> Path:
    ex = NeckStretchLeft()
    j = ex.target.joints[0]
    t, tilt = _synthetic_left_hold(ex.target.hold_seconds)

    acc = HoldAccumulator()
    mult, running, scoring_from = [], [], None
    for ti, a in zip(t, tilt):
        m = frame_multiplier(ex.target, {j.name: float(a)})
        acc.add(1 / FPS, m)
        if acc.scoring and scoring_from is None:
            scoring_from = ti
        mult.append(m)
        running.append(acc.mean if acc.scoring else np.nan)
    result = score_hold(ex.name, ex.target, acc, 0, 0, {})
    assert scoring_from is not None, "the synthetic hold never started scoring"

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]}
    )
    for ax in (ax1, ax2):
        ax.axvspan(0, scoring_from, color=MUTED, alpha=0.12, lw=0)
    ax1.text(
        scoring_from + 0.4,
        -6,
        f"← grace ({scoring_from:.1f} s): moving into the pose, not scored",
        ha="left",
        va="center",
        color=INK_2,
        fontsize=8,
    )

    lo, hi = j.target_deg - j.dead_zone, j.target_deg + j.dead_zone
    ax1.axhspan(lo, hi, color=BLUE, alpha=0.10, lw=0)
    ax1.axhline(j.target_deg, color=BLUE, ls="--", lw=1)
    ax1.plot(t, tilt, color=INK_2, lw=1.4)
    ax1.text(
        t[-1],
        j.target_deg + j.dead_zone + 1.5,
        f"target {j.target_deg:+.0f}° ± {j.dead_zone:.0f}° dead zone",
        ha="right",
        va="bottom",
        color=INK,
        fontsize=8,
    )
    ax1.annotate(
        "drift",
        (12.75, -17.5),
        xytext=(14.6, -9),
        color=INK,
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color=MUTED),
    )
    ax1.annotate(
        "tracking lost\n(excluded)",
        (18.4, -36),
        xytext=(19.6, -14),
        color=INK,
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color=MUTED),
    )
    ax1.set_ylabel("Tilt angle (°)")
    ax1.set_ylim(-48, 5)
    ax1.set_title("Example: One Hold → Set Score")

    ax2.plot(t, mult, color=BLUE, lw=1.4, label="per-frame multiplier")
    ax2.plot(t, running, color=ORANGE, label="running set score (mean)")
    ax2.text(
        t[-1],
        result.mean_multiplier - 0.07,
        f"set score {result.score}/100",
        ha="right",
        color=INK,
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    ax2.set_ylim(-0.03, 1.12)
    ax2.set_ylabel("Multiplier")
    ax2.set_xlabel("Hold time (s)")
    ax2.set_xlim(0, t[-1])
    ax2.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=9)
    return _save(fig, out_dir, "15c_hold_score_example.png")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot the smoothstep scoring figures.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "fig")
    args = p.parse_args()
    for fn in (fig15_curve, fig15b_tilt_windows, fig15c_hold_example):
        print(fn(args.out_dir).relative_to(ROOT))


if __name__ == "__main__":
    main()
