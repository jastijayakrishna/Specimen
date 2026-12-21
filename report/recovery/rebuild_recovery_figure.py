"""Rebuild the Stage I figure from the bundled 10-second test outcomes."""

import argparse
import csv
import json
from collections.abc import Iterator
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parents[1] / "results"
PRACTICES = ("self_found_0", "self_found_1", "self_found_2")
REFERENCES = {"G1": "quicker", "H1": "with_it_quick"}


def counts() -> Iterator[tuple[str, int, list[int]]]:
    """Check the exported outcomes against the experiment's published totals."""
    with (RESULTS / "humanoid_recovery_trials.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    published = json.loads((RESULTS / "self_found.json").read_text(encoding="utf-8"))
    if {row["robot"] for row in rows} != set(REFERENCES):
        raise ValueError("Expected exactly two robots, G1 and H1")
    for robot, reference in REFERENCES.items():
        trials = [row for row in rows if row["robot"] == robot]
        expected = published[robot.lower()]["watched_10_s"]
        if len(trials) != expected["runs"] or len({row["seed"] for row in trials}) != len(trials):
            raise ValueError(f"{robot}: missing or repeated trials")
        outcomes = {}
        for response, expected_falls in expected["falls"].items():
            times = [float(row[response]) for row in trials if row[response]]
            if len(times) != expected_falls or any(not 0 <= time <= 10 for time in times):
                raise ValueError(f"{robot}, {response}: inconsistent fall times")
            outcomes[response] = [bool(row[response]) for row in trials]
        for response, paired in expected["against_carry_on"].items():
            before_after = list(zip(outcomes["carry_on"], outcomes[response], strict=True))
            if (before_after.count((True, False)), before_after.count((False, True))) != (
                paired["falls_prevented"], paired["falls_caused"]
            ):
                raise ValueError(f"{robot}, {response}: paired results differ")
        plotted = ("carry_on", reference, *PRACTICES)
        yield robot, len(trials), [sum(outcomes[response]) for response in plotted]


def main() -> None:
    """Verify 10-second Stage I counts and write the main recovery figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT / "humanoid_recovery.png")
    args = parser.parse_args()
    labels = ("Unchanged policy", "Hand-written response", "Practice 1", "Practice 2", "Practice 3")
    colors = ("#64748b", "#c47b22", "#136d76", "#136d76", "#136d76")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Recovery responses found through practice reduced falls", fontsize=15, weight="bold")
    fig.supxlabel("Falls within 10 seconds of the alarm", fontsize=10)
    for axis, (robot, n, falls) in zip(axes, counts(), strict=True):
        bars = axis.barh(range(len(labels)), falls, color=colors, height=0.63)
        axis.bar_label(bars, padding=5, fontsize=10)
        axis.set_title(f"Unitree {robot}  ·  {n} paired pushes", fontsize=11, loc="left", pad=10)
        axis.set_yticks(range(len(labels)), labels)
        axis.set(xlim=(0, 310), xticks=(0, 100, 200, 300))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e2e8f0")
        axis.tick_params(length=0, labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(False)
        print(f"{robot} ({n} pushes): " + ", ".join(f"{label} {count}" for label, count in zip(labels, falls, strict=True)))
    axes[0].invert_yaxis()
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
