"""Stage NW: does it matter that the practice robots were worn? Protocol in report/notes.md.

Stage TR's training once more, with the same practice robots, pushes, loads and random numbers, but on the day each robot was
new. This network and Stage TR's three then walk on other robots, new and worn, all with the correction from the robot's own reading.

    python -m robot.unworn --workers 17
"""

import argparse
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import repeated as tr
from robot import retrained as wr
from robot import simulated
from robot.checkpoint import read_trials, write_json, write_trials
from robot.paths import RESULTS

NAME = "unworn"
OUT, TRIALS = RESULTS / f"{NAME}.json", RESULTS / f"{NAME}-trials.json.gz"
BASE = 600_000_000                                       # test robots and pushes; practice has Stage TR's seeds
CLOSE = 0.03                                             # a difference inside this is called none


def networks(weights: np.ndarray, gyro: float) -> dict[str, wr.Brain | None]:
    """Stage TR's arms, and the network that never met a worn robot."""
    before = read_trials(tr.TRIALS)
    return tr.networks(np.array(before["brain"]["weights"], np.float32), before["gyro"]) | {"unworn": (weights, gyro)}


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    interval, worn, new = ag.intervals(t["falls"]), slice(1, None), slice(0, 1)

    def gap(a: str, b: str, ages: slice) -> dict[str, Any]:
        return interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())

    def both(r: Any, p: Any, ages: slice) -> Any:
        return ((r["first"][p] + r["second"][p]) / 2 - r["unworn"][p])[:, ages].mean()

    out: dict[str, Any] = {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()},
                           "unworn_minus_today": gap("unworn", "today", worn), "unworn_minus_today_new": gap("unworn", "today", new),
                           "second_minus_unworn": gap("second", "unworn", worn), "first_minus_unworn": gap("first", "unworn", worn),
                           "both_minus_unworn": interval(lambda r, p: both(r, p, worn)), "both_minus_unworn_new": interval(lambda r, p: both(r, p, new)),
                           "added_by_wear": interval(lambda r, p: both(r, p, worn) - both(r, p, new)),
                           "quiet_walks": {"fell": int(sum(x["fell"] for x in t["walks"])), "error": round(float(np.mean([x["error"] for x in t["walks"]])), 4)},
                           "training": {"kept": t["brain"]["iteration"], "validation": [[h["iteration"], h["validation"], h["falls"]] for h in t["brain"]["history"] if "validation" in h]}}
    low, high = out["both_minus_unworn"]["ci95_with_pushes"]
    out["verdicts"] = {"nw1": out["unworn_minus_today"]["ci95_with_pushes"][1] < 0,
                       "nw2": max(out[f"{arm}_minus_unworn"]["ci95_with_pushes"][1] for arm in ("first", "second")) < 0, "nw3": out["added_by_wear"]["ci95_with_pushes"][1] < 0}
    out["no_difference"] = -CLOSE < low and high < CLOSE
    return out


def run(workers: int) -> None:
    torque = simulated.quiet_torques(tr.ROBOT)
    trials = tr.tested(NAME, BASE, tr.trained(torque, workers, name=NAME, worn=False), networks, torque, workers)
    write_trials(TRIALS, trials)
    write_json(OUT, analysed(trials))
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
