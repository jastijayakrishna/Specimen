"""Stage SC: is a stronger correction better? Everyday life as in Stage EL, on new robots: the new reader with every joint driven harder by the
average wear it reads, against the correction so far, Stage RM's reader, and a robot whose joints are simply stiffer and that reads nothing.
Protocol in report/notes.md.

    python -m robot.ageing_stronger --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import ageing_everyday as el
from robot.paths import RESULTS
from robot.stats import at_least

NAME = "ageing-stronger"
OUT, TRIALS = RESULTS / f"{NAME}.json", RESULTS / f"{NAME}-trials.json.gz"
BASE = {"h1": 540_000_000, "g1": 550_000_000}       # robots +0; pushes +10,000; quiet walks from +100,000
ARMS = ("reflex", "repaired", "everyday", "stronger", "stiffer")
LIFE = el.CHECKS.index(1.0)


def hottest(t: dict[str, Any], arm: str) -> np.ndarray:
    """Each robot's most loaded motor in the check walks at the design life: its mean squared torque over that of quiet walking when new."""
    return (np.array([life[LIFE]["heat"] for life in t["lives"][arm]]) / np.array(t["torque"]) ** 2).max(1)


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    interval, worn, new = ag.intervals(t["falls"]), slice(1, None), slice(0, 1)

    def gap(b: str, ages: slice) -> dict[str, Any]:
        return interval(lambda r, p: (r["stronger"][p][:, ages] - r[b][p][:, ages]).mean())

    out: dict[str, Any] = {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()}, "share": t["share"],
                           "removed": {arm: interval(ag.removed(arm)) for arm in ARMS[1:]}, "stronger_minus_reflex_new": gap("reflex", new)}
    out |= {f"stronger_minus_{b}": gap(b, worn) for b in ARMS if b != "stronger"}
    out["walks_fell"] = {arm: np.sum([[x["fell"] for x in life] for life in lives], 0).tolist() for arm, lives in t["lives"].items()}
    out["hottest_motor"] = {arm: round(float(np.median(hottest(t, arm))), 4) for arm in t["lives"]}
    high = {b: out[f"stronger_minus_{b}"]["ci95_with_pushes"][1] for b in ARMS if b != "stronger"}
    out["verdicts"] = ({"sc1": high["everyday"] < 0} if len(t["torque"]) == 12 else {"sc2": high["everyday"] <= 0.05}) | {
        "sc3": high["stiffer"] < 0, "sc4": bool(at_least(0.05, out["stronger_minus_reflex_new"]["value"])), "sc5": high["repaired"] <= 0.05,
        "sc6": out["hottest_motor"]["stronger"] <= 1.25 * out["hottest_motor"]["everyday"]}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    el.run(parser.parse_args().workers, NAME, BASE, ARMS, analysed)
