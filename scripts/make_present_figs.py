"""Generate all presentation figures into fig/.

Every data figure parses its numbers from the actual report / source file named
in the task — nothing is hardcoded from memory. If a source file is missing or a
table can't be parsed, that figure is SKIPPED (printed to stdout) rather than
fabricated. Schematic figures are drawn with matplotlib patches (default style).

Run:  uv run python scripts/make_present_figs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "fig"
SRC = ROOT / "src"

COREML_MD = ROOT / "docs" / "perf" / "2026-05-23-coreml-experiment.md"
RULES_HOLD = SRC / "analysis" / "rules_hold.py"
EVAL_MD = ROOT / "docs" / "evaluation" / "2026-06-11-scoring-accuracy-investigation.md"
TYPES_PY = SRC / "analysis" / "types.py"
ANGLES_PY = SRC / "analysis" / "angles.py"


class SkipFigure(Exception):
    """Raised when a figure cannot be produced from real data."""


def _read(path: Path) -> str:
    if not path.exists():
        raise SkipFigure(f"{path.relative_to(ROOT)} missing")
    return path.read_text()


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Parsers (read numbers straight out of the project files)
# ---------------------------------------------------------------------------
def _md_table_cells(line: str) -> list[str]:
    return [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]


def parse_coreml_pipeline() -> list[dict]:
    """Parse the Pass-2 'Full pipeline' table: mode / accel / median ms / fps / speedup."""
    text = _read(COREML_MD)
    idx = text.find("### Full pipeline")
    if idx == -1:
        raise SkipFigure("'### Full pipeline' table not found in coreml md")
    rows: list[dict] = []
    started = False
    for line in text[idx:].splitlines():
        s = line.strip()
        if not s.startswith("|"):
            if started:
                break
            continue
        started = True
        cells = _md_table_cells(s)
        if len(cells) < 5:
            continue
        c0 = cells[0].lower()
        if "lightweight" in c0:
            mode = "lightweight"
        elif "balanced" in c0:
            mode = "balanced"
        elif "performance" in c0:
            mode = "performance"
        else:
            continue  # header / separator
        try:
            median = float(cells[2])
            fps = float(cells[3])
        except ValueError:
            continue
        sp = re.search(r"([\d.]+)", cells[4])
        rows.append(
            {
                "mode": mode,
                "accel": cells[1],
                "median": median,
                "fps": fps,
                "speedup": float(sp.group(1)) if sp else None,
            }
        )
    if not rows:
        raise SkipFigure("no rows parsed from Full pipeline table")
    return rows


def parse_rubric_constants() -> dict:
    """Read the 50/30/20 budget and the 0.4 decay rate out of rules_hold.py."""
    text = _read(RULES_HOLD)
    dur = re.search(r"(\d+)\s*\*\s*duration_ratio", text)
    prec = re.search(r"round\(\s*(\d+)\s*\*\s*\(1\.0", text)
    stab = re.search(
        r"(\d+)\s*\*\s*math\.exp\(\s*-\s*([\d.]+)\s*\*\s*drift_count", text
    )
    if not (dur and prec and stab):
        raise SkipFigure("could not parse score_hold constants from rules_hold.py")
    return {
        "duration": int(dur.group(1)),
        "precision": int(prec.group(1)),
        "stability": int(stab.group(1)),
        "decay": float(stab.group(2)),
    }


def parse_severity_cap() -> float:
    """Confirm the severity ramp `min(1.0, (deviation - tol)/tol)` is in rules_hold.py."""
    text = _read(RULES_HOLD)
    m = re.search(r"min\(\s*([\d.]+)\s*,\s*\(deviation - j\.tolerance_deg\)", text)
    if not m:
        raise SkipFigure("severity ramp formula not found in rules_hold.py")
    return float(m.group(1))


def parse_band_accuracy() -> list[tuple[str, list[float]]]:
    """Parse §3 per-folder in-band %: rows of (exercise, [cat_0, cat_50, cat_100])."""
    text = _read(EVAL_MD)
    out: list[tuple[str, list[float]]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|") or "cat_" not in s:
            continue
        cells = _md_table_cells(s)
        if len(cells) < 6:
            continue
        exercise = cells[1]
        pct = re.findall(r"([\d.]+)%", cells[-1])
        if len(pct) != 3:
            continue
        out.append((exercise, [float(p) for p in pct]))
    if len(out) != 6:
        raise SkipFigure(f"expected 6 band rows, parsed {len(out)}")
    return out


def parse_retune() -> dict:
    """Parse §7 before/after in-band for 5_cat_100, 6_cat_100, and Overall(all 480)."""
    text = _read(EVAL_MD)
    want = {
        "5_cat_100": "5_cat_100",
        "6_cat_100": "6_cat_100",
        "Overall (all 480)": "Overall",
    }
    found: dict[str, tuple[float, float]] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = _md_table_cells(s)
        if len(cells) != 3:
            continue
        for key, label in want.items():
            if cells[0].startswith(key):
                nums = re.findall(r"([\d.]+)%", cells[1] + " " + cells[2])
                if len(nums) == 2:
                    found[label] = (float(nums[0]), float(nums[1]))
    if len(found) != 3:
        raise SkipFigure(f"expected 3 re-tune rows, parsed {sorted(found)}")
    return found


def parse_hold_states() -> list[str]:
    """Read the HoldState enum member names from types.py."""
    text = _read(TYPES_PY)
    m = re.search(r"class HoldState\(Enum\):(.*?)(?:\n\n|\nclass |\n@)", text, re.S)
    if not m:
        raise SkipFigure("HoldState enum not found in types.py")
    return re.findall(r"^\s*([A-Z_]+)\s*=", m.group(1), re.M)


# ---------------------------------------------------------------------------
# Data figures
# ---------------------------------------------------------------------------
def fig02_perf_coreml() -> Path:
    rows = parse_coreml_pipeline()
    modes = ["lightweight", "balanced", "performance"]
    cpu: dict[str, float] = {}
    coreml: dict[str, float] = {}
    fps: dict[str, float] = {}
    speed: dict[str, float | None] = {}
    for r in rows:
        if r["accel"].lower() == "cpu":
            cpu[r["mode"]] = r["median"]
        elif "coreml" in r["accel"].lower():
            coreml[r["mode"]] = r["median"]
            fps[r["mode"]] = r["fps"]
            speed[r["mode"]] = r["speedup"]

    missing = [m for m in modes if m not in cpu or m not in coreml]
    if missing:
        raise SkipFigure(f"missing CPU/CoreML rows for: {missing}")

    x = np.arange(len(modes))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    b_cpu = ax.bar(x - w / 2, [cpu[m] for m in modes], w, label="CPU")
    b_cml = ax.bar(x + w / 2, [coreml[m] for m in modes], w, label="CoreML (ANE)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylabel("median latency per frame (ms, log)")
    ax.set_title("2D pose latency: CPU vs CoreML (ANE)")
    ax.legend()

    for m, bar in zip(modes, b_cpu):
        ax.annotate(
            f"{cpu[m]:.0f} ms",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for m, bar in zip(modes, b_cml):
        txt = f"{coreml[m]:.1f} ms\n{fps[m]:.0f} fps"
        if speed[m]:
            txt += f"\n{speed[m]:.2f}x"
        ax.annotate(
            txt,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    # Call out the balanced (default) speedup explicitly.
    bi = modes.index("balanced")
    if speed["balanced"]:
        ax.annotate(
            f"balanced default:\n{speed['balanced']:.2f}x faster -> {fps['balanced']:.0f} fps",
            (bi, cpu["balanced"]),
            (bi - 0.1, cpu["balanced"] * 1.4),
            ha="center",
            fontsize=8,
            arrowprops=dict(arrowstyle="->"),
        )
    return _save(fig, "02_perf_coreml.png")


def fig08_rubric() -> Path:
    c = parse_rubric_constants()
    parts = [
        ("Duration", c["duration"]),
        ("Precision", c["precision"]),
        ("Stability", c["stability"]),
    ]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    left = 0.0
    for label, val in parts:
        ax.barh([0], [val], left=left, label=f"{label} ({val})")
        ax.text(
            left + val / 2, 0, f"{label}\n{val}", ha="center", va="center", fontsize=9
        )
        left += val
    ax.set_xlim(0, left)
    ax.set_yticks([])
    ax.set_xlabel("points")
    ax.set_title(f"Hold-score rubric ({int(left)}-pt total)")
    return _save(fig, "08_rubric.png")


def fig08b_severity_ramp() -> Path:
    cap = parse_severity_cap()
    tol = 10.0  # sample tolerance (deg) for illustration
    dev = np.linspace(0, 2.5 * tol, 400)
    severity = np.clip((dev - tol) / tol, 0.0, cap)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(dev, severity)
    ax.axvline(tol, linestyle="--", color="gray")
    ax.axvline(2 * tol, linestyle="--", color="gray")
    ax.text(tol, 1.02, "tolerance edge", ha="center", fontsize=8)
    ax.text(2 * tol, 1.02, "2x tolerance", ha="center", fontsize=8)
    ax.set_xlabel("|measured - target|  (deg, sample tol = 10)")
    ax.set_ylabel("severity")
    ax.set_ylim(0, 1.15)
    ax.set_title("Per-frame severity ramp")
    return _save(fig, "08b_severity_ramp.png")


def fig08c_stability_decay() -> Path:
    c = parse_rubric_constants()
    n = np.arange(0, 9)
    stability = c["stability"] * np.exp(-c["decay"] * n)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.stem(n, stability)
    ax.set_xlabel("drift_count")
    ax.set_ylabel("stability points")
    ax.set_title(
        f"Stability score vs drift count  ({c['stability']}*exp(-{c['decay']}*n))"
    )
    return _save(fig, "08c_stability_decay.png")


def fig10_band_heatmap() -> Path:
    rows = parse_band_accuracy()
    labels = [r[0] for r in rows]
    grid = np.array([r[1] for r in rows], dtype=float)
    cols = ["cat_0", "cat_50", "cat_100"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(grid, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.0f}%",
                ha="center",
                va="center",
                color="w",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, label="% in-band")
    ax.set_title("Scoring band accuracy (% in-band)")
    return _save(fig, "10_band_heatmap.png")


def fig11_retune_beforeafter() -> Path:
    d = parse_retune()
    groups = ["5_cat_100", "6_cat_100", "Overall"]
    before = [d[g][0] for g in groups]
    after = [d[g][1] for g in groups]
    x = np.arange(len(groups))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    b0 = ax.bar(x - w / 2, before, w, label="before (run1)")
    b1 = ax.bar(x + w / 2, after, w, label="after re-tune")
    for bars in (b0, b1):
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.1f}%",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(["5_cat_100", "6_cat_100", "overall (480)"])
    ax.set_ylabel("% in-band")
    ax.set_ylim(0, 100)
    ax.set_title("In-band accuracy: before vs after re-tune")
    ax.legend()
    return _save(fig, "11_retune_beforeafter.png")


def fig07_frontier() -> Path:
    """Pareto latency-vs-accuracy — only if a real results JSON exists."""
    import json

    candidates = list(ROOT.glob("research/**/*.json")) + list(
        ROOT.glob("**/frontier*.json")
    )
    data = None
    for c in candidates:
        try:
            obj = json.loads(c.read_text())
        except Exception:
            continue
        if (
            isinstance(obj, dict)
            and obj
            and all(
                isinstance(v, dict) and "AP" in v and "latency_ms" in v
                for v in obj.values()
            )
        ):
            data = obj
            break
    if data is None:
        raise SkipFigure("no frontier results JSON ({name:{AP,latency_ms}}) found")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, r in data.items():
        ax.scatter(r["latency_ms"], r["AP"])
        ax.annotate(name, (r["latency_ms"], r["AP"]))
    ax.set_xlabel("latency (ms)")
    ax.set_ylabel("accuracy (AP/PCK)")
    ax.set_title("Accuracy vs latency frontier")
    return _save(fig, "07_frontier.png")


# ---------------------------------------------------------------------------
# Schematic figures (matplotlib patches, default style, no data)
# ---------------------------------------------------------------------------
def _box(ax, xy, w, h, text, fontsize=9):
    ax.add_patch(Rectangle(xy, w, h, fill=False))
    ax.text(
        xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize
    )


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="->", mutation_scale=14))


def fig01_pipeline() -> Path:
    stages = [
        "Camera",
        "YOLOX-m\n(detect)",
        "crop",
        "RTMPose-m",
        "COCO-17\nkeypoints",
        "measure",
    ]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    w, h, gap, y = 1.5, 1.0, 0.5, 0.0
    x = 0.0
    centers = []
    for s in stages:
        _box(ax, (x, y), w, h, s)
        centers.append((x, x + w))
        x += w + gap
    for (_l, r), (nl, _nr) in zip(centers[:-1], centers[1:]):
        _arrow(ax, (r, y + h / 2), (nl, y + h / 2))
    ax.set_xlim(-0.3, x)
    ax.set_ylim(-0.3, h + 0.3)
    ax.axis("off")
    ax.set_title("2D pose pipeline (per frame)")
    return _save(fig, "01_pipeline.png")


def fig05_angles() -> Path:
    # Definitions per src/analysis/angles.py:
    #  (a) head_lateral_tilt_2d: atan2(lateral, up) of nose vs mid-shoulder
    #  (b) elbow_extension_2d: angle_between_3_points(shoulder, elbow, wrist) (arccos)
    #  (c) forward_head_offset_normalized_2d: |ear_x - shoulder_x| / shoulder_width
    if not ANGLES_PY.exists():
        raise SkipFigure("angles.py missing")
    nose = np.array([0.0, 3.0])
    l_sh, r_sh = np.array([-1.2, 2.0]), np.array([1.2, 2.0])
    l_ear, r_ear = np.array([-0.5, 3.0]), np.array([0.5, 3.0])
    l_el, r_el = np.array([-2.2, 1.0]), np.array([2.2, 1.0])
    l_wr, r_wr = np.array([-2.8, 0.0]), np.array([2.0, 0.2])
    mid_sh = (l_sh + r_sh) / 2

    fig, ax = plt.subplots(figsize=(7, 5))
    pts = [nose, l_sh, r_sh, l_ear, r_ear, l_el, r_el, l_wr, r_wr]
    for p in pts:
        ax.plot(*p, "o", color="black")
    for a, b in [(l_sh, r_sh), (l_sh, l_el), (l_el, l_wr), (r_sh, r_el), (r_el, r_wr)]:
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", color="gray")

    # (a) atan2 single-vector: nose -> mid-shoulder vs vertical
    ax.plot([mid_sh[0], nose[0]], [mid_sh[1], nose[1]], "-", color="black")
    ax.plot([mid_sh[0], mid_sh[0]], [mid_sh[1], mid_sh[1] + 1.2], "--", color="black")
    ax.annotate(
        "(a) head tilt\natan2(lateral, up)",
        (nose[0], nose[1]),
        (nose[0] - 3.2, nose[1] + 0.6),
        fontsize=9,
        arrowprops=dict(arrowstyle="->"),
    )

    # (b) arccos 3-point at the right elbow, draw an arc
    v1 = r_sh - r_el
    v2 = r_wr - r_el
    a1 = np.degrees(np.arctan2(v1[1], v1[0]))
    a2 = np.degrees(np.arctan2(v2[1], v2[0]))
    arc = Arc(
        (float(r_el[0]), float(r_el[1])),
        1.2,
        1.2,
        angle=0,
        theta1=min(a1, a2),
        theta2=max(a1, a2),
    )
    ax.add_patch(arc)
    ax.annotate(
        "(b) elbow\narccos(sh, el, wr)",
        (r_el[0], r_el[1]),
        (r_el[0] + 0.4, r_el[1] - 1.1),
        fontsize=9,
        arrowprops=dict(arrowstyle="->"),
    )

    # (c) normalized ratio: ear-shoulder offset / shoulder width
    ax.annotate(
        "", (l_ear[0], 3.55), (l_sh[0], 3.55), arrowprops=dict(arrowstyle="<->")
    )
    ax.annotate("", (l_sh[0], 1.6), (r_sh[0], 1.6), arrowprops=dict(arrowstyle="<->"))
    ax.text(-0.85, 3.7, "ear-sh offset", fontsize=8, ha="center")
    ax.text(0, 1.45, "shoulder width", fontsize=8, ha="center", va="top")
    ax.text(-3.2, 1.9, "(c) forward-head\noffset / shoulder_width", fontsize=9)

    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-0.6, 4.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("2D angle principles (from analysis/angles.py)")
    return _save(fig, "05_angles.png")


def fig09_fsm() -> Path:
    states = parse_hold_states()  # IDLE, ENTERING, HOLDING, DRIFTED, COMPLETE
    need = {"IDLE", "ENTERING", "HOLDING", "DRIFTED", "COMPLETE"}
    if not need.issubset(set(states)):
        raise SkipFigure(f"HoldState missing expected members: {need - set(states)}")
    pos = {
        "IDLE": (0.5, 2.0),
        "ENTERING": (3.0, 2.0),
        "HOLDING": (5.5, 2.0),
        "COMPLETE": (8.0, 2.0),
        "DRIFTED": (5.5, 0.3),
    }
    w, h = 1.7, 0.8
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for name, (x, y) in pos.items():
        _box(ax, (x, y), w, h, name)

    def edge(a, b, label, dy=0.0):
        (xa, ya), (xb, yb) = pos[a], pos[b]
        _arrow(ax, (xa + w, ya + h / 2 + dy), (xb, yb + h / 2 + dy))
        ax.text(
            (xa + w + xb) / 2,
            (ya + yb) / 2 + h / 2 + dy + 0.12,
            label,
            ha="center",
            fontsize=7,
        )

    edge("IDLE", "ENTERING", "in target")
    edge("ENTERING", "HOLDING", "stable >= window")
    edge("HOLDING", "COMPLETE", "duration met")
    # ENTERING -> IDLE (lost target), drawn below
    _arrow(
        ax,
        (pos["ENTERING"][0], pos["ENTERING"][1] + 0.15),
        (pos["IDLE"][0] + w, pos["IDLE"][1] + 0.15),
    )
    ax.text(1.9, 1.75, "lost", ha="center", fontsize=7)
    # HOLDING <-> DRIFTED and DRIFTED -> ENTERING
    _arrow(
        ax,
        (pos["HOLDING"][0] + w / 2, pos["HOLDING"][1]),
        (pos["DRIFTED"][0] + w / 2, pos["DRIFTED"][1] + h),
    )
    ax.text(6.5, 1.2, "drift", fontsize=7)
    _arrow(
        ax,
        (pos["DRIFTED"][0] + w / 3, pos["DRIFTED"][1] + h),
        (pos["HOLDING"][0] + w / 3, pos["HOLDING"][1]),
    )
    ax.text(5.4, 1.2, "regain", fontsize=7, ha="right")
    _arrow(
        ax,
        (pos["DRIFTED"][0], pos["DRIFTED"][1] + h / 2),
        (pos["ENTERING"][0] + w / 2, pos["ENTERING"][1]),
    )
    ax.text(3.9, 0.8, "past grace", fontsize=7)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("HoldFSM state diagram")
    return _save(fig, "09_fsm.png")


def fig13_tts_flow() -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.0))
    main = ["Thai text", "Gemini TTS", "WAV", "afplay"]
    w, h, gap, y = 1.8, 0.9, 0.6, 1.6
    x, centers = 0.0, []
    for s in main:
        _box(ax, (x, y), w, h, s)
        centers.append(x)
        x += w + gap
    for i in range(len(main) - 1):
        _arrow(ax, (centers[i] + w, y + h / 2), (centers[i + 1], y + h / 2))
    # fallback branch from Gemini TTS on error
    _box(ax, (centers[1], 0.2), w, h, "say -v Kanya\n(fallback)")
    _arrow(ax, (centers[1] + w / 2, y), (centers[1] + w / 2, 0.2 + h))
    ax.text(centers[1] + w / 2 + 0.1, 1.35, "on error", fontsize=7)
    _arrow(ax, (centers[1] + w, 0.2 + h / 2), (centers[3], y))
    ax.set_xlim(-0.3, x)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    ax.set_title("TTS flow")
    return _save(fig, "13_tts_flow.png")


def fig14_threading() -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    cols = [
        ("Main loop", "camera -> pose ->\nscore -> render"),
        ("LLMWorker", "drop-stale\nsubmissions"),
        ("TTSWorker", "spoken cue +\nfeedback"),
    ]
    w, h, gap, y = 2.6, 1.6, 0.6, 0.8
    x = 0.0
    for title, body in cols:
        _box(ax, (x, y), w, h, f"{title}\n\n{body}")
        x += w + gap
    ax.set_xlim(-0.3, x)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("Threading model (3 daemon threads)")
    return _save(fig, "14_threading.png")


# ---------------------------------------------------------------------------
# Model figure (try/except, SKIP if models / fixtures missing)
# ---------------------------------------------------------------------------
def fig03_attention_heatmap() -> Path:
    try:
        import cv2  # noqa: F401

        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        from pose2d import Pose2D  # type: ignore

        fixtures = sorted((ROOT / "tests" / "fixtures").glob("*.jpg"))
        if not fixtures:
            raise SkipFigure("no fixture image in tests/fixtures/")
        img_path = fixtures[0]
        img = cv2.imread(str(img_path))
        if img is None:
            raise SkipFigure(f"could not read {img_path.name}")

        pose = Pose2D()
        _kps, _scores, heatmaps = pose.infer_with_heatmaps(img)  # noqa: F841
        if heatmaps is None:
            raise SkipFigure("infer_with_heatmaps returned no simcc heatmaps")

        agg = heatmaps.max(axis=0)
        agg = cv2.resize(agg, (img.shape[1], img.shape[0]))
        rng = float(agg.max() - agg.min())
        agg = (agg - agg.min()) / (rng + 1e-9)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.imshow(agg, cmap="jet", alpha=0.5)
        ax.axis("off")
        ax.set_title(f"RTMPose attention ({img_path.name})")
        return _save(fig, "03_attention_heatmap.png")
    except SkipFigure:
        raise
    except Exception as e:  # model load / inference failure
        raise SkipFigure(f"model path failed: {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
FIGURES = [
    ("fig01_pipeline", fig01_pipeline),
    ("fig02_perf_coreml", fig02_perf_coreml),
    ("fig03_attention_heatmap", fig03_attention_heatmap),
    ("fig05_angles", fig05_angles),
    ("fig07_frontier", fig07_frontier),
    ("fig08_rubric", fig08_rubric),
    ("fig08b_severity_ramp", fig08b_severity_ramp),
    ("fig08c_stability_decay", fig08c_stability_decay),
    ("fig09_fsm", fig09_fsm),
    ("fig10_band_heatmap", fig10_band_heatmap),
    ("fig11_retune_beforeafter", fig11_retune_beforeafter),
    ("fig13_tts_flow", fig13_tts_flow),
    ("fig14_threading", fig14_threading),
]


def main() -> None:
    created: list[str] = []
    skipped: list[tuple[str, str]] = []
    for name, fn in FIGURES:
        try:
            out = fn()
            created.append(out.name)
            print(f"OK: {out.relative_to(ROOT)}")
        except SkipFigure as e:
            skipped.append((name, str(e)))
            print(f"SKIPPED: {name} ({e})")

    print("\n=== summary ===")
    print(f"created ({len(created)}):")
    for n in created:
        print(f"  fig/{n}")
    print(f"skipped ({len(skipped)}):")
    for n, reason in skipped:
        print(f"  {n}: {reason}")
    print(
        "\nAll plotted numbers parsed at runtime from: "
        "docs/perf/2026-05-23-coreml-experiment.md, src/analysis/rules_hold.py, "
        "docs/evaluation/2026-06-11-scoring-accuracy-investigation.md, "
        "src/analysis/types.py, src/analysis/angles.py."
    )


if __name__ == "__main__":
    main()
