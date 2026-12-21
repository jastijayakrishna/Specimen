"""Rebuild the README figure from the saved trials: how well each method ranks the danger of robots that walk normally."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robot import twin as tw
from robot import twin_mismatch as tm
from robot.checkpoint import read_trials

HERE = Path(__file__).resolve().parent
TWIN, LOOKUP, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def ranked(p: np.ndarray, s: dict) -> tuple[float, float, float]:
    """Spearman with the robots' danger, and its 95% bootstrap interval over robots."""
    delta, ids = s["delta"], s["ids"]
    lo, hi = np.nanquantile([tw.rho(p[b], delta[b]) for b in s["boots"]], [0.025, 0.975])
    return tw.rho(p[ids], delta[ids]), float(lo), float(hi)


def rows(robot: str) -> list[tuple[str, str, tuple[float, float, float]]]:
    t = read_trials(tw.TRIALS)[robot]
    s = tw.sample(t)
    out = [("Look-up, damage kind in its library", LOOKUP, ranked(np.array(t["lookup"]["seen"], float), s)),
           ("Look-up, damage kind not in its library", LOOKUP, ranked(np.array(t["lookup"]["unseen"], float), s)),
           ("Twin, exact model", TWIN, ranked(tw.predicted(t["twin_falls"], t["twin_chance"]), s))]
    for path, label in ((tm.TRIALS, "Twin, wrong masses (±10%) and floor grip"), (tm.P_TRIALS, "Twin, also wrong joint dynamics, contact, solver")):
        if path.is_file():
            m = read_trials(path)[robot]
            out.append((label, TWIN, ranked(np.nan_to_num(tw.predicted(m["twin_falls"], m["chance"]), nan=0.0), s)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "safety.png")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, robot, name in zip(axes, ("h1", "g1"), ("Unitree H1", "Unitree G1"), strict=True):
        data = rows(robot)
        ceiling = read_trials(tw.TRIALS)[robot]
        split = tw.analysed(ceiling)["label_ceiling"]
        ax.axvline(split, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(split - 0.02, len(data) - 0.45, f"best possible ({split:.2f})", ha="right", va="center", fontsize=8, color=MUTED)
        for i, (_, color, (r, lo, hi)) in enumerate(data):
            y = len(data) - 1 - i
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(r, y, "o", ms=9, color=color, mec="white", mew=2)
            ax.text(lo - 0.03, y, f"{r:.2f}", ha="right", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(data))[::-1], [d[0] for d in data])
        ax.set_xlim(-0.1, 1.08)
        ax.set_ylim(-0.6, len(data) - 0.2)
        ax.set_title(name, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("Spearman rank correlation with measured danger (95% interval)", fontsize=10, color=INK)
    fig.savefig(args.output, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
