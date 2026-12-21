"""Rebuild the G1 pilot figure from the frozen choices and bundled trial outcomes."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Verify frozen speed-transfer choices against trial outcomes and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "speed-transfer.png")
    args = parser.parse_args()
    data = json.loads((HERE.parents[1] / "results/speed-transfer.json").read_text(encoding="utf-8"))
    plan, trials = data["plan"], data["trials"]["holdout"]
    if [r["seed"] for r in trials] != list(range(410000, 410000 + plan["test_n"])):
        raise ValueError("Missing or repeated holdout seed")
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    for method, label, style, color in (
        ("fresh", "Start fresh", "o-", "#286d99"),
        ("memory", "Remember and adapt", "s--", "#bc591d"),
        ("reuse", "Reuse unchanged", "^:", "#437b56"),
    ):
        curves = []
        for block, scored in zip(plan["policies"], data["result"]["blocks"], strict=True):
            counts = [sum(row["falls"][name] for row in trials) for name in block[method]]
            if counts != [point["test_falls"] for point in scored[method]]:
                raise ValueError(f"Frozen choices disagree with the reported {method} curve")
            curves.append(counts)
        ax.plot(
            plan["checkpoints"],
            100 * np.mean(curves, axis=0) / len(trials),
            style,
            color=color,
            label=label,
            linewidth=2,
            markersize=7,
            markerfacecolor="none",
        )
    ax.set(
        title="Does slower-walking practice transfer to faster walking?",
        xlabel="New-speed practice pushes available",
        ylabel="Falls per 100 test pushes",
        xticks=plan["checkpoints"],
        ylim=(0, None),
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
