"""The paper's two figures: one H1 test push replayed three ways from its alarm, and the joint moves' learning curve.

    python -m paper.figures
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from robot.checkpoint import read_json
from robot.core import HORIZON, MOVE_ROWS, build_episode, lever, realistic_walker, steps, to_alarm
from robot.evolve import BATCH, POPULATION
from robot.new_moves import BASE, OUT, TEST_SEED, network, unpack
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.walker import CTRL_HZ, FALL_TILT, fallen

HERE = Path(__file__).parent


def tilts(alarm, choice, walker, move=None) -> list[float]:
    """Tilt (degrees) at every row from the alarm until the fall or the end of the run."""
    alarm.run.load(alarm.state)
    out = []
    for k, row in enumerate(steps(alarm.run, choice, alarm.felt, alarm.command, HORIZON - alarm.run.row)):
        out.append(float(np.degrees(row["tilt"])))
        if fallen(row["height"], row["tilt"], walker.fall_height):
            break
        if move is not None and k < MOVE_ROWS:
            walker.target = walker.target + move(row, k + 1).astype(np.float32)
    return out


def push_figure() -> None:
    walker, gyro = realistic_walker("h1")
    run = build_episode(walker, TEST_SEED["h1"], TEST_STRENGTH["h1"], True)
    before: list[float] = []
    alarm, _ = to_alarm(run, gyro, see=lambda row: before.append(float(np.degrees(row["tilt"]))))
    assert alarm is not None
    base, theta = menu("h1")[BASE["h1"]], np.array(read_json(OUT)["h1"]["theta"])
    arms = {"do nothing": tilts(alarm, lever(), walker), "knob response": tilts(alarm, base, walker),
            "knob response + learned moves": tilts(alarm, base, walker, network(unpack(theta, "h1"), walker))}
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    t0 = (alarm.row + 1) / CTRL_HZ
    ax.plot(np.arange(len(before)) / CTRL_HZ + 1 / CTRL_HZ, before, color="0.3")
    for (name, tilt), color in zip(arms.items(), ("0.55", "tab:red", "tab:blue"), strict=True):
        ax.plot(t0 + np.arange(len(tilt)) / CTRL_HZ, tilt, color=color, label=name)
        if tilt[-1] > np.degrees(FALL_TILT) or len(tilt) < HORIZON - alarm.row - 1:
            ax.plot(t0 + (len(tilt) - 1) / CTRL_HZ, tilt[-1], "x", color=color, markersize=8)
    ax.axvspan(run.at / CTRL_HZ, (run.at + 10) / CTRL_HZ, color="0.85", label="push (200 ms)")
    ax.axvline(alarm.row / CTRL_HZ, color="k", linestyle=":", label="gyro alarm")
    ax.axhline(np.degrees(FALL_TILT), color="k", linewidth=0.5)
    ax.set(xlim=(2.5, 7.5), ylim=(0, 50), xlabel="time (s)", ylabel="tilt (deg)")
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_push.png", dpi=200)


def training_figure() -> None:
    training = read_json(OUT)["h1"]["training"]
    checked = [(g + 1, v) for g, _, v in training["curve"] if v is not None]
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.plot([0] + [g * POPULATION * BATCH / 1000 for g, _ in checked], [training["knob_validation"]] + [v for _, v in checked], "o-", color="tab:blue")
    ax.axhline(training["knob_validation"], color="tab:red", linestyle="--", label="knob response alone")
    ax.set(xlabel="simulated recoveries (thousands)", ylabel="validation score")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_training.png", dpi=200)


if __name__ == "__main__":
    push_figure()
    training_figure()
