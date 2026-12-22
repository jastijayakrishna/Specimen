"""Stage G of acting on an alarm: practice as a real robot could do it, one lever tried per alarm, on both robots. See report/notes.md.

Stage D rewound the simulator to try every lever on each alarm state. Here a practice run goes to its first velocity alarm and
gets one lever, chosen by Thompson sampling from what the earlier runs taught. A lever is then proven or not from those tries
alone, and the rule "always the proven lever" is measured on fresh pushes, where every lever is tried at each alarm state.
There are two practices: Thompson sampling alone, and the same with every fifth run given carry on.

Record, one robot and part per process:         .venv/Scripts/python.exe -I robot/recovery/practice.py g1 thompson      (and: g1 with_control, g1 test, h1 ...)
Then, for results/practice.json:                .venv/Scripts/python.exe -I robot/recovery/practice.py
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import append_csv_row, read_csv_rows
from robot.paths import DATA as DATA_ROOT
from robot.paths import RESULTS
from robot.recovery import h1
from robot.recovery.branch import SETS
from robot.recovery.decide import LEVERS, NAMES, REAL, alarm_state
from robot.recovery.noise import alarm_states, paired, run_stage
from robot.recovery.run import calibration, stage2_alarm
from robot.walker import Walker

OUT = RESULTS / "practice.json"
ARMS = [NAMES[i] for i in REAL]             # carry on and the seven real levers of stage D
PRACTICE_RUNS, DRAWS = 1500, 100_000
PRACTICES = {"thompson": (0, 0), "with_control": (5, 2_000)}        # which runs are given carry on (every fifth, or none), and its seeds' distance from the robot's first
# Per robot: where its data goes, the first practice seed, the span of practice pushes (m/s), the first test seed, the test pushes.
ROBOTS = {
    "g1": (DATA_ROOT / "practice", 40_000, (1.0, 3.0), 60_000, SETS["push"]),
    "h1": (h1.DATA / "practice", 50_000, (1.0, 2.5), 70_000, (1.0, 1.5, 2.0)),
}


def saved(path: Path, *, repair: bool = False) -> np.ndarray:
    """The practice runs so far, a row each: seed, push strength, lever, alarm row (-1: no alarm), push row, seconds from the alarm to the fall (nan: none)."""
    return read_csv_rows(path, default_width=6, min_commas=5, repair=repair)


def tally(rows: np.ndarray, levers: int = len(ARMS)) -> tuple[np.ndarray, np.ndarray]:
    """Per lever: how often it was tried at an alarm, and how often the robot then did not fall."""
    if len(rows) == 0:
        zeros = np.zeros(levers, dtype=int)
        return zeros, zeros.copy()
    lever, alarmed, fell = rows[:, 2].astype(int), rows[:, 3] >= 0, ~np.isnan(rows[:, 5])
    tries = np.bincount(lever[alarmed], minlength=levers)
    return tries, tries - np.bincount(lever[alarmed & fell], minlength=levers)


def posterior(tries: np.ndarray, stayed_up: np.ndarray, rng: np.random.Generator, size: int | tuple[int, ...] | None = None) -> np.ndarray:
    """Draws of each lever's chance of no fall, from a flat prior and its tries."""
    return rng.beta(1 + stayed_up, 1 + tries - stayed_up, size)


def pick(run: int, tries: np.ndarray, stayed_up: np.ndarray, rng: np.random.Generator, control: int = 0) -> int:
    """The one lever of practice run number `run`. Thompson sampling: the lever whose one draw is highest.

    With `control`, every control-th run is given carry on instead, so that carry on stays tried while a lever looks better."""
    return 0 if control and run % control == control - 1 else int(np.argmax(posterior(tries, stayed_up, rng)))


def proven(tries: np.ndarray, stayed_up: np.ndarray, rng: np.random.Generator) -> int:
    """The lever that practice proves, or 0, carry on.

    A lever counts if it beats carry on in all but its share of 5% of the draws, the 5% being split among the levers.
    Of those that count, the one whose chance of no fall has the highest 5th percentile."""
    draws = posterior(tries, stayed_up, rng, (DRAWS, len(tries)))
    counts = np.mean(draws[:, 1:] > draws[:, :1], axis=0) >= 1 - 0.05 / (len(tries) - 1)
    return 1 + int(np.argmax(np.where(counts, np.quantile(draws[:, 1:], 0.05, axis=0), -1))) if counts.any() else 0


def practise(
    walker: Walker,
    path: Path,
    first_seed: int,
    pushes: tuple[float, float],
    expected: np.ndarray,
    threshold: dict[str, float],
    control: int = 0,
    runs: int = PRACTICE_RUNS,
) -> None:
    """Practice up to run number `runs`, each run appended to `path` as it ends. A run with no alarm teaches nothing.

    Started again, it carries on from the saved runs: a run's lever depends only on its seed and the runs before it."""
    if not 0 <= runs <= PRACTICE_RUNS:
        raise ValueError(f"Requested practice runs must be between 0 and {PRACTICE_RUNS}")
    strengths = np.random.default_rng([first_seed, 3]).uniform(*pushes, PRACTICE_RUNS)
    history = saved(path, repair=True)
    if (
        history.shape[1] != 6
        or len(history) > PRACTICE_RUNS
        or not np.array_equal(history[:, 0], first_seed + np.arange(len(history)))
        or not np.array_equal(history[:, 1], strengths[:len(history)])
    ):
        raise ValueError(f"Unexpected practice history in {path}")
    tried, up = tally(history)
    for i in range(len(history), runs):
        seed = first_seed + i
        lever = pick(i, tried, up, np.random.default_rng([seed, 2]), control)
        state = alarm_state(walker, seed, "push", float(strengths[i]), expected, threshold, {ARMS[lever]: LEVERS[ARMS[lever]]})
        append_csv_row(path, (seed, strengths[i], lever, state["alarm_row"], state["mishap_row"], state["fall_s"][0]))
        if state["alarm_row"] >= 0:
            tried[lever] += 1
            up[lever] += int(np.isnan(state["fall_s"][0]))


def alarm_of(robot: str) -> tuple[np.ndarray, dict[str, float]]:
    """The robot's expected contacts and alarm thresholds, from its own mishap-free runs."""
    return calibration(h1.quiet(None))[:2] if robot == "h1" else stage2_alarm()


def record(robot: str, part: str) -> None:
    """Record one Stage G practice or test cohort for `robot`."""
    data, practice_seed, pushes, test_seed, strengths = ROBOTS[robot]
    walker, (expected, threshold) = Walker(robot), alarm_of(robot)
    data.mkdir(parents=True, exist_ok=True)
    if part in PRACTICES:
        control, offset = PRACTICES[part]
        practise(walker, data / f"{part}.csv", practice_seed + offset, pushes, expected, threshold, control)
    else:
        for n, strength in enumerate(strengths):
            h1.tested(walker, data / f"test_{strength}.npz", test_seed + n * h1.TEST_RUNS, float(strength), expected, threshold, LEVERS)


def tables() -> dict[str, Any]:
    """Compute Stage G practice and test summary tables."""
    rng, out = np.random.default_rng(0), {}
    for robot, (data, _, _, _, strengths) in ROBOTS.items():
        out[robot] = {}
        for practice in PRACTICES:
            rows = saved(data / f"{practice}.csv")
            tries, stayed_up = tally(rows)
            out[robot][practice] = {
                "runs": len(rows),
                "runs_with_no_alarm": int((rows[:, 3] < 0).sum()),
                "tries": dict(zip(ARMS, tries.tolist(), strict=True)),
                "no_fall": dict(zip(ARMS, stayed_up.tolist(), strict=True)),
                "proven_lever": ARMS[proven(tries, stayed_up, rng)],
            }
        for name, recorded in h1.with_pooled({str(strength): data / f"test_{strength}.npz" for strength in strengths}).items():       # the proven-lever rule's falls are its lever's
            fell, out[robot][name] = alarm_states(recorded, LEVERS)
            out[robot][name] |= paired(fell, rng)
    return out


if __name__ == "__main__":
    run_stage(record, tables, OUT, sys.argv[1:])
