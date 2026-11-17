"""Stage G of acting on an alarm: practice as a real robot could do it, one lever tried per alarm, on both robots. See NOTES.md.

Stage D rewound the simulator to try every lever on each alarm state. Here a practice run goes to its first velocity alarm and
gets one lever, chosen by Thompson sampling from what the earlier runs taught. A lever is then proven or not from those tries
alone, and the rule "always the proven lever" is measured on fresh pushes, where every lever is tried at each alarm state.
There are two practices: Thompson sampling alone, and the same with every fifth run given carry on.

Record, one robot and part per process:         .venv/Scripts/python.exe -I experiments/step7_humanoid/practice.py g1 thompson      (and: g1 with_control, g1 test, h1 ...)
Then, for results/practice.json:                .venv/Scripts/python.exe -I experiments/step7_humanoid/practice.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]        # -I leaves this folder and the repo root off the path
import h1
from branch import SETS
from decide import LEVERS, NAMES, REAL, alarm_state
from noise import alarm_states, paired
from run import calibration
from walker import Walker

OUT = Path(__file__).with_name("results") / "practice.json"
ARMS = [NAMES[i] for i in REAL]             # carry on and the seven real levers of stage D
PRACTICE_RUNS, DRAWS = 1500, 100_000
PRACTICES = {"thompson": (0, 0), "with_control": (5, 2_000)}        # which runs are given carry on (every fifth, or none), and its seeds' distance from the robot's first
# Per robot: where its data goes, the first practice seed, the span of practice pushes (m/s), the first test seed, the test pushes.
ROBOTS = {"g1": (Path("data/humanoid/practice"), 40_000, (1.0, 3.0), 60_000, SETS["push"]),
          "h1": (h1.DATA / "practice", 50_000, (1.0, 2.5), 70_000, (1.0, 1.5, 2.0))}


def saved(path):
    """The practice runs so far, a row each: seed, push strength, lever, alarm row (-1: no alarm), push row, seconds from the alarm to the fall (nan: none)."""
    return np.loadtxt(path, delimiter=",", ndmin=2) if path.exists() else np.empty((0, 6))


def tally(rows, levers=len(ARMS)) -> tuple:
    """Per lever: how often it was tried at an alarm, and how often the robot then did not fall."""
    lever, alarmed, fell = rows[:, 2].astype(int), rows[:, 3] >= 0, ~np.isnan(rows[:, 5])
    tries = np.bincount(lever[alarmed], minlength=levers)
    return tries, tries - np.bincount(lever[alarmed & fell], minlength=levers)


def posterior(tries, stayed_up, rng, size=None):
    """Draws of each lever's chance of no fall, from a flat prior and its tries."""
    return rng.beta(1 + stayed_up, 1 + tries - stayed_up, size)


def pick(run, tries, stayed_up, rng, control=0) -> int:
    """The one lever of practice run number `run`. Thompson sampling: the lever whose one draw is highest.

    With `control`, every control-th run is given carry on instead, so that carry on stays tried while a lever looks better."""
    return 0 if control and run % control == control - 1 else int(np.argmax(posterior(tries, stayed_up, rng)))


def proven(tries, stayed_up, rng) -> int:
    """The lever that practice proves, or 0, carry on.

    A lever counts if it beats carry on in all but its share of 5% of the draws, the 5% being split among the levers.
    Of those that count, the one whose chance of no fall has the highest 5th percentile."""
    draws = posterior(tries, stayed_up, rng, (DRAWS, len(tries)))
    counts = np.mean(draws[:, 1:] > draws[:, :1], axis=0) >= 1 - 0.05 / (len(tries) - 1)
    return 1 + int(np.argmax(np.where(counts, np.quantile(draws[:, 1:], 0.05, axis=0), -1))) if counts.any() else 0


def practise(walker, path, first_seed, pushes, expected, threshold, control=0, runs=PRACTICE_RUNS):
    """Practice up to run number `runs`, each run appended to `path` as it ends. A run with no alarm teaches nothing.

    Started again, it carries on from the saved runs: a run's lever depends only on its seed and the runs before it."""
    strengths = np.random.default_rng([first_seed, 3]).uniform(*pushes, PRACTICE_RUNS)
    for i in range(len(saved(path)), runs):
        seed = first_seed + i
        lever = pick(i, *tally(saved(path)), np.random.default_rng([seed, 2]), control)
        state = alarm_state(walker, seed, "push", strengths[i], expected, threshold, {ARMS[lever]: LEVERS[ARMS[lever]]})
        with path.open("a") as file:
            file.write(",".join(map(str, (seed, strengths[i], lever, state["alarm_row"], state["mishap_row"], state["fall_s"][0]))) + "\n")


def alarm_of(robot) -> tuple:
    """The robot's expected contacts and alarm thresholds, from its own mishap-free runs."""
    return calibration(h1.quiet(None) if robot == "h1" else None)[:2]


def record(robot, part):
    data, practice_seed, pushes, test_seed, strengths = ROBOTS[robot]
    walker, (expected, threshold) = Walker(robot), alarm_of(robot)
    data.mkdir(parents=True, exist_ok=True)
    if part in PRACTICES:
        control, offset = PRACTICES[part]
        practise(walker, data / f"{part}.csv", practice_seed + offset, pushes, expected, threshold, control)
    else:
        for n, strength in enumerate(strengths):
            h1.tested(walker, data / f"test_{strength}.npz", test_seed + n * h1.TEST_RUNS, strength, expected, threshold, LEVERS)


def tables() -> dict:
    rng, out = np.random.default_rng(0), {}
    for robot, (data, _, _, _, strengths) in ROBOTS.items():
        out[robot] = {}
        for practice in PRACTICES:
            rows = saved(data / f"{practice}.csv")
            tries, stayed_up = tally(rows)
            out[robot][practice] = {"runs": len(rows), "runs_with_no_alarm": int((rows[:, 3] < 0).sum()), "tries": dict(zip(ARMS, tries.tolist())),
                                    "no_fall": dict(zip(ARMS, stayed_up.tolist())), "proven_lever": ARMS[proven(tries, stayed_up, rng)]}
        for name, recorded in h1.with_pooled({str(strength): data / f"test_{strength}.npz" for strength in strengths}).items():       # the proven-lever rule's falls are its lever's
            fell, out[robot][name] = alarm_states(recorded, LEVERS)
            out[robot][name] |= paired(fell, rng)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        OUT.write_text(json.dumps(tables(), indent=1))
        print(OUT.read_text())
