"""Rebuild the README's chart from the saved trials: how often robots fall under a push as they wear, by what their motors are told."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robot import ageing as ag
from robot.checkpoint import read_trials

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LINES = (("reflex", "No correction", "#f47230", "-"), ("fleet", "Same correction\nfor every robot", "#8a8a8a", (0, (4, 2))), ("self", "Each robot corrects\nits own wear", "#257de0", "-"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "ageing.png")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    trials, ages = read_trials(ag.TRIALS), 100 * np.array([0, *ag.PUSHED])
    for ax, robot, name in zip(axes, ("g1", "h1"), ("Unitree G1", "Unitree H1"), strict=True):
        interval = ag.intervals(trials[robot]["falls"])
        for arm, label, color, dash in LINES:
            at = [interval(lambda x, p, arm=arm, k=k: 100 * x[arm][p, k].mean()) for k in range(len(ages))]
            mean, (lo, hi) = [x["value"] for x in at], np.transpose([x["ci95_with_pushes"] for x in at])
            ax.fill_between(ages, lo, hi, color=color, alpha=0.14, lw=0)
            ax.plot(ages, mean, color=color, lw=2, ls=dash, marker="o", ms=7, mec="white", mew=1.5)
            ax.text(155, mean[-1], f"{mean[-1]:.0f}  {label}", va="center", fontsize=9, color=INK, linespacing=1.15)
        ax.set_title(name, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xticks(ages, ["new", "50%", "100%", "150%"])
        ax.set_xlim(-5, 218)
        ax.set_ylim(0, 100)
        ax.hlines(range(20, 101, 20), -5, 152, color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_bounds(-5, 152)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Falls per 100 hard pushes", color=INK)
    fig.supxlabel("Share of the design life used", fontsize=10, color=INK)
    fig.savefig(args.output, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
