"""Stage F of acting on an alarm: do the velocity alarm and stage D's proven lever, untuned, carry over to a second robot, the Unitree H1? See report/notes.md.

Mishap-free runs give the alarm its threshold, as in stage 2. A scan of pushes with no lever finds the three strengths where
falls and recoveries mix. Fresh runs at those strengths then go to their first velocity alarm, and from the state there carry
on, the dummy and the lever are tried. No sensor noise.

Record, one part per process:                   .venv/Scripts/python.exe -I robot/recovery/h1.py quiet       (and: scan)
then one chosen strength per process:           .venv/Scripts/python.exe -I robot/recovery/h1.py 0           (and: 1, 2)
Then, for results/h1.json:                      .venv/Scripts/python.exe -I robot/recovery/h1.py
"""

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import load_npz, save_npz_atomic
from robot.paths import DATA as DATA_ROOT
from robot.paths import RESULTS
from robot.recovery.decide import alarm_state
from robot.recovery.noise import LEVERS, QUIET_RUNS, alarm_on_quiet_runs, alarm_states, logs, paired, run_stage
from robot.recovery.run import calibration, walk
from robot.stats import share
from robot.walker import H1_FALL_HEIGHT, Walker, fallen

DATA, OUT = DATA_ROOT / "h1", RESULTS / "h1.json"
SCAN, SCAN_RUNS, SCAN_SEED = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0), 30, 1_000       # pushes (m/s) with no lever, on seeds used for nothing else
TEST_RUNS, TEST_SEED = 150, 30_000                                          # per chosen strength, on seeds no stage has used


def quiet(walker: Walker | None) -> dict[str, np.ndarray]:
    """The mishap-free logs, on stage 2's seeds."""
    return logs(walker, DATA / "normal.npz", range(QUIET_RUNS))


def scan(walker: Walker | None) -> list[np.ndarray]:
    """Per scanned strength, [run, row]: is the robot down?"""
    recorded = [
        logs(walker, DATA / f"scan_{v}.npz", range(SCAN_SEED + i * SCAN_RUNS, SCAN_SEED + (i + 1) * SCAN_RUNS), "push", v)
        for i, v in enumerate(SCAN)
    ]
    return [fallen(log["height"], log["tilt"], H1_FALL_HEIGHT) for log in recorded]


def chosen(falls: list[int] | np.ndarray) -> list[float]:
    """The three scanned strengths whose falls are closest to a half, a quarter and three quarters of the runs, taken in that order, none twice.

    On a tie the half takes the weakest push and the other two the push nearest to the half's."""
    left, out = dict(zip(SCAN, falls, strict=True)), []
    for part in (0.5, 0.25, 0.75):
        near = out[0] if out else 0
        out.append(min(left, key=lambda v: (abs(left[v] - part * SCAN_RUNS), abs(v - near))))
        del left[out[-1]]
    return sorted(out)


def tested(
    walker: Walker,
    path: Path,
    first_seed: int,
    strength: float,
    expected: np.ndarray,
    threshold: dict[str, float],
    levers: Mapping[str, Any],
    runs: int = TEST_RUNS,
    horizon: int | None = None,
) -> None:
    """The alarm states of `runs` pushed runs, every lever tried at each: recorded once. x, the learner's inputs, is not kept."""
    if not path.exists():
        states = [alarm_state(walker, first_seed + i, "push", strength, expected, threshold, levers, horizon) for i in range(runs)]
        save_npz_atomic(path, {k: np.array([s[k] for s in states]) for k in states[0] if k != "x"})


def with_pooled(files: Mapping[str, Path]) -> dict[str, list[dict[str, np.ndarray]]]:
    """{name: its recorded test set} and, under "pooled", all of them."""
    sets = {name: [load_npz(file)] for name, file in files.items()}
    return sets | {"pooled": [s for (s,) in sets.values()]}


def record(part: str) -> None:
    """Record a quiet, scan, or indexed strength cohort for Stage F."""
    walker = Walker("h1")
    if part == "quiet":
        quiet(walker)
    elif part == "scan":
        scan(walker)
    else:
        expected, threshold, _, _ = calibration(quiet(walker))
        strength = chosen([int(down.any(axis=1).sum()) for down in scan(walker)])[int(part)]
        tested(walker, DATA / f"push_{strength}.npz", TEST_SEED + int(part) * TEST_RUNS, strength, expected, threshold, LEVERS)


def tables() -> dict[str, Any]:
    """Compute Stage F H1 transfer summary tables."""
    rng, scanned = np.random.default_rng(0), scan(None)
    falls = [int(down.any(axis=1).sum()) for down in scanned]
    out: dict[str, Any] = {
        "walk": walk(robot="h1"),
        "fall_height_m": H1_FALL_HEIGHT,
        **alarm_on_quiet_runs(quiet(None), H1_FALL_HEIGHT),
        "scan": {"falls_of_30": dict(zip(map(str, SCAN), falls, strict=True)), "still_down_at_10_s": share(np.concatenate([down[down.any(axis=1), -1] for down in scanned]))},
        "chosen": chosen(falls),
    }
    sets = with_pooled({str(strength): DATA / f"push_{strength}.npz" for strength in out["chosen"]})
    for name, recorded in sets.items():
        fell, out[name] = alarm_states(recorded)
        out[name] |= paired(fell, rng)
    lever_outcomes = [out[name]["against_carry_on"]["with_it_half_stiff"] for name in sets]
    out["carries_over"] = bool(
        lever_outcomes[-1]["difference_in_fall_rate"] < 0
        and lever_outcomes[-1]["mcnemar_p"] < 0.05
        and all(c["falls_prevented"] > c["falls_caused"] for c in lever_outcomes[:-1])
    )
    return out


if __name__ == "__main__":
    run_stage(record, tables, OUT, sys.argv[1:2])
