"""Rebuild the charts of the ageing study from the saved trials: falls over a robot's life, the wear reader on a real G1, six ways to wear."""

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from robot import ageing as ag
from robot import ageing_calendar, ageing_stronger, layer
from robot import ageing_worlds as aw
from robot import real_g1 as rg
from robot import retrained as wr
from robot.checkpoint import read_json, read_trials

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NONE, FLEET, OWN = "#f47230", "#8a8a8a", "#257de0"
LINES = (("reflex", "No correction", NONE, "-"), ("fleet", "Same correction\nfor every robot", FLEET, (0, (4, 2))), ("self", "Each robot corrects\nits own wear", OWN, "-"))
TRAINED, BOTH = "#8a5cd6", "#0f8a5f"
RIVALS = (("reflex", "Unitree's\ncontroller", NONE, "-"), ("trained", "Trained on\nworn robots", TRAINED, (0, (4, 2))), ("self", "Unitree's, corrects\nits own wear", OWN, "-"), ("both", "Both", BOTH, "-"))
NAMES = (("g1", "Unitree G1"), ("h1", "Unitree H1"))


def plain(ax: Any, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def ageing(ax: Any, name: str, falls: dict[str, Any], lines: Any, apart: float = 0) -> None:
    """Falls over a robot's life, one named line for each arm; the names of the last two lines are moved `apart` from each other."""
    ages, interval = 100 * np.array([0, *ag.PUSHED]), ag.intervals(falls)
    for arm, label, color, dash in lines:
        at = [interval(lambda x, p, arm=arm, k=k: 100 * x[arm][p, k].mean()) for k in range(len(ages))]
        mean, (lo, hi) = [x["value"] for x in at], np.transpose([x["ci95_with_pushes"] for x in at])
        ax.fill_between(ages, lo, hi, color=color, alpha=0.14, lw=0)
        ax.plot(ages, mean, color=color, lw=2, ls=dash, marker="o", ms=7, mec="white", mew=1.5)
        ax.text(155, mean[-1] + {"fleet": apart, "self": -apart}.get(arm, 0), f"{mean[-1]:.0f}  {label}", va="center", fontsize=9, color=INK, linespacing=1.15)
    plain(ax, name)
    ax.set_xticks(ages, ["new", "50%", "100%", "150%"])
    ax.set_xlim(-5, 218)
    ax.set_ylim(0, 100)
    ax.hlines(range(20, 101, 20), -5, 152, color=GRID, lw=0.8, zorder=0)
    ax.spines["bottom"].set_bounds(-5, 152)


def rivals() -> Any:
    fig, ax = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
    falls = read_trials(ag.TRIALS)["g1"]["falls"]
    ageing(ax, NAMES[0][1], {arm: falls[arm] for arm in ("reflex", "self")} | read_trials(wr.TRIALS)["g1"]["falls"], RIVALS)
    ax.set_xlim(-5, 225)
    ax.set_ylabel("Falls per 100 hard pushes", color=INK)
    ax.set_xlabel("Share of the design life used", color=INK, x=0.33)
    return fig


def life() -> Any:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    trials = read_trials(ag.TRIALS)
    for ax, (robot, name) in zip(axes, NAMES, strict=True):
        ageing(ax, name, trials[robot]["falls"], LINES)
    axes[0].set_ylabel("Falls per 100 hard pushes", color=INK)
    fig.supxlabel("Share of the design life used", fontsize=10, color=INK)
    return fig


def everyday() -> Any:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    own, average = read_trials(ageing_stronger.TRIALS), read_trials(ageing_calendar.TRIALS)
    for ax, (robot, name) in zip(axes, NAMES, strict=True):
        falls = {"reflex": own[robot]["falls"]["reflex"], "fleet": average[robot]["falls"]["stronger"], "self": own[robot]["falls"]["stronger"]}
        ageing(ax, name, falls, [(arm, {"fleet": "Told the average\nwear of all robots"}.get(arm, label), *look) for arm, label, *look in LINES], apart=6)
    axes[0].set_ylabel("Falls per 100 pushes", color=INK)
    fig.supxlabel("Share of the design life used", fontsize=10, color=INK)
    return fig


def real() -> Any:
    """Wear added to a real G1's signals against what the reader made of them; hollow: nothing added, so all that is read is error."""
    t = read_trials(rg.TRIALS)["rg3"]
    true, got, quiet = (np.array(x, float) for x in (t["worn"]["true"], t["worn"]["read"], t["quiet"]["own"]))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for ax, k, joints, name, most in zip(axes, (1, 1, 0), (rg.FIRM, rg.ANKLES, rg.FIRM), ("Friction, hips and knees", "Friction, ankles", "Lost strength, hips and knees"), (3.15, 3.15, 0.8), strict=True):
        x, y = true[:, k][:, joints].ravel(), got[:, k][:, joints].ravel()
        ax.plot([0, most], [0, most], color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot(x, y, "o", ms=4, color=OWN, alpha=0.45, mec="none")
        ax.plot(np.zeros(quiet[:, k][:, joints].size), quiet[:, k][:, joints].ravel(), "o", ms=4, mfc="none", mec=NONE, mew=0.8, alpha=0.6)
        ax.text(0.04 * most, 0.97 * most, f"correlation {np.corrcoef(x, y)[0, 1]:.2f}", va="top", fontsize=9, color=INK)
        ax.text(0.04 * most, -0.33 * most, "orange: nothing added, all error", va="center", fontsize=8, color=MUTED)
        plain(ax, name)
        ax.set_xlim(-0.04 * most, most)
        ax.set_ylim(-0.4 * most, most)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("added (times the joint's quiet torque)" if k else "added (share of strength)", fontsize=9, color=INK)
    axes[0].set_ylabel("read from the real signals", color=INK)
    return fig


def worlds() -> Any:
    result = read_json(aw.OUT)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
    for ax, (robot, name) in zip(axes, NAMES, strict=True):
        for i, world in enumerate(aw.WORLDS):
            rate, y = {k: 100 * v for k, v in result[robot][world]["fall_rate"].items()}, len(aw.WORLDS) - 1 - i
            ax.plot([rate["self"], rate["none"]], [y, y], color=GRID, lw=3, zorder=0, solid_capstyle="round")
            ax.plot(rate["new"], y, "|", ms=13, color=INK, mew=1.5)
            for arm, color in (("none", NONE), ("fleet", FLEET), ("self", OWN)):
                ax.plot(rate[arm], y, "o", ms=6 if arm == "fleet" else 9, color=color, mec="white", mew=1.2)
        plain(ax, name)
        ax.set_yticks(range(len(aw.WORLDS))[::-1], [{"heat": "heat speeds up wear"}.get(w, w) for w in aw.WORLDS])
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    marks = [Line2D([], [], ls="", marker=m, ms=s, color=c, mec=c if m == "|" else "white", mew=1.5) for m, s, c in (("|", 13, INK), ("o", 9, OWN), ("o", 6, FLEET), ("o", 9, NONE))]
    fig.legend(marks, ["when new", "corrects its own wear", "same correction for every robot", "no correction"], loc="outside upper center", ncols=4, frameon=False, fontsize=9)
    fig.supxlabel("Falls per 100 hard pushes at the end of the design life", fontsize=10, color=INK)
    return fig


def controllers() -> Any:
    """Worn robots' falls under the eight controllers made by others, with slow motors."""
    falls = read_json(layer.OUT)["slow"]["comparisons"]["UL2"]
    arms = (("none", "No correction", NONE), ("average", "Average correction for that wear and age, stiffer joints", FLEET), ("self, stiffer", "Each robot reads its own wear, stiffer joints", OWN))
    robots = (("Unitree G1", {"DeepMind": "DeepMind", "OpenTrack": "OpenTrack", "Unitree": "Unitree, newer", "Falcon": "FALCON", "AmazonPPO": "Amazon, first", "AmazonSAC": "Amazon, second"}),
              ("Booster T1", {"BoosterPPO": "Amazon, first", "BoosterSAC": "Amazon, second"}))
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.6), sharex=True, height_ratios=[6, 2], layout="constrained")
    for ax, (robot, names) in zip(axes, robots, strict=True):
        plain(ax, robot)
        for i, (arm, label, color) in enumerate(arms):
            bars = ax.barh(np.arange(len(names)) + 0.27 * (i - 1), [falls[n][arm] for n in names], 0.24, color=color, label=f"{label}: {sum(x[arm] for x in falls.values()):,} falls in all")
            ax.bar_label(bars, padding=3, fontsize=8.5, color=INK)
        ax.set_yticks(range(len(names)), names.values(), color=INK)
        ax.margins(y=0.02)
        ax.invert_yaxis()
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", frameon=False, fontsize=10)
    return fig


def frames() -> Any:
    """Three moments of the README's video: the push, the fall, and the end."""
    video, moments = Image.open(Path(__file__).with_name("ageing.gif")), (20, 30, 70)
    fig, axes = plt.subplots(3, 1, figsize=(5, 6.2), layout="constrained")
    for ax, k in zip(axes, moments, strict=True):
        video.seek(k)
        ax.imshow(video.convert("RGB").crop((0, 0, video.width, 372)))
        ax.axis("off")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    for name, draw in (("everyday", everyday), ("ageing", life), ("trained", rivals), ("real-g1", real), ("worlds", worlds), ("controllers", controllers), ("paper-frames", frames)):
        draw().savefig(args.output / f"{name}.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
