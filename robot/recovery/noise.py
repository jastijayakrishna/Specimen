"""Stage E of acting on an alarm: do the velocity alarm and stage D's proven lever survive sensor noise? See report/notes.md.

At each level a share of the noise the policy was trained with (walker.NOISE) is in every reading, the policy's and the alarm's.
Per level: mishap-free runs give the alarm its threshold, as in stage 2; then fresh runs with one mishap each go to their first
velocity alarm, and from the state there carry on, the dummy and the lever are tried, all three under the same noise to come.

Record, one level per process:                  .venv/Scripts/python.exe -I robot/recovery/noise.py 0.5
Then, for results/noise.json:                   .venv/Scripts/python.exe -I robot/recovery/noise.py
"""

import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import load_npz, save_npz_atomic
from robot.paths import DATA as DATA_ROOT
from robot.paths import RESULTS
from robot.recovery.alarm import held_maxima
from robot.recovery.branch import SETS
from robot.recovery.decide import LEVERS as STAGE_D
from robot.recovery.decide import alarm_state
from robot.recovery.run import CALIBRATE, FIT, calibration
from robot.stats import compare, quartiles, share
from robot.walker import CTRL_HZ, FALL_HEIGHT, Walker, episode, fallen

DATA, OUT = DATA_ROOT / "noise", RESULTS / "noise.json"
LEVELS = (0.0, 0.25, 0.5, 1.0)
LEVERS = {name: STAGE_D[name] for name in ("carry_on", "dummy_0", "with_it_half_stiff")}       # the last is the lever stage D's practice proved
QUIET_RUNS, TEST_RUNS, FIRST_SEED = 350, 100, 20_000        # mishap-free runs on stage 2's seeds; test seeds no stage has used


def logs(walker: Walker | None, path: Path, seeds: Iterable[int], mishap: str | None = None, strength: float | None = None) -> dict[str, np.ndarray]:
    """The logs of one run per seed: recorded once, then read."""
    if not path.exists():
        assert walker is not None
        runs = [episode(walker, seed, mishap, strength) for seed in seeds]
        save_npz_atomic(path, {k: np.array([r[k] for r in runs]) for k in runs[0]})
    return load_npz(path)


def quiet(walker: Walker | None, level: float) -> dict[str, np.ndarray]:
    """The level's mishap-free logs."""
    return logs(walker, DATA / str(level) / "normal.npz", range(QUIET_RUNS))


def record(level: float) -> None:
    """Record Stage E alarm states across all mishaps and strengths for `level`."""
    walker = Walker(noise=level)
    expected, threshold, _, _ = calibration(quiet(walker, level))
    seed = FIRST_SEED
    for mishap, strengths in SETS.items():
        for strength in strengths:
            target = DATA / str(level) / f"{mishap}_{strength}.npz"
            if not target.exists():
                states = [alarm_state(walker, seed + i, mishap, strength, expected, threshold, LEVERS) for i in range(TEST_RUNS)]
                save_npz_atomic(target, {k: np.array([s[k] for s in states]) for k in states[0]})
                print(level, target.name, flush=True)
            seed += TEST_RUNS


def alarm_on_quiet_runs(normal: dict[str, np.ndarray], fall_height: float = FALL_HEIGHT) -> dict[str, Any]:
    """The velocity alarm's threshold from mishap-free runs, and its false alarms on those that did not set it."""
    _, threshold, _, score = calibration(normal)
    return {
        "threshold_m_per_s": threshold["velocity"],
        "false_alarms_fresh_mishap_free": share(held_maxima(score["velocity"][FIT + CALIBRATE:]) > threshold["velocity"]),
        "mishap_free_runs_that_fell": int(fallen(normal["height"], normal["tilt"], fall_height).any(axis=1).sum()),
    }


def alarm_states(sets: Iterable[dict[str, np.ndarray]], levers: Mapping[str, Any] = LEVERS) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Of recorded test sets: per lever, whether each alarm state fell under it; and what the alarm did."""
    set_list = list(sets)
    d = {k: np.concatenate([c[k] for c in set_list]) for k in ("alarm_row", "mishap_row", "fall_s", "fell_unwarned")}
    warned = d["alarm_row"] >= 0
    late = (d["alarm_row"] - d["mishap_row"])[warned]
    return dict(zip(levers, ~np.isnan(d["fall_s"][warned]).T, strict=True)), {
        "runs": len(warned),
        "alarm_states": int(warned.sum()),
        "falls_without_an_alarm": int(d["fell_unwarned"].sum()),
        "alarm_before_the_mishap": int((late < 0).sum()),
        "alarm_s_after_the_mishap": quartiles((late[late >= 0] + 1) / CTRL_HZ),
    }


def paired(fell: Mapping[str, np.ndarray], rng: np.random.Generator) -> dict[str, Any]:
    """Falls under each lever on the same states, and each lever against carry on."""
    return {
        "falls": {name: int(f.sum()) for name, f in fell.items()},
        "against_carry_on": {name: compare(f, fell["carry_on"], rng) for name, f in fell.items() if name != "carry_on"},
    }


def tables() -> dict[str, Any]:
    """Compute Stage E sensor-noise summary tables across noise levels."""
    rng, out = np.random.default_rng(0), {}
    for level in LEVELS:
        out[str(level)], tested = alarm_on_quiet_runs(quiet(None, level)), {}
        for mishap, strengths in SETS.items():
            tested[mishap], out[str(level)][mishap] = alarm_states(
                [load_npz(DATA / str(level) / f"{mishap}_{s}.npz") for s in strengths]
            )
        tested["all_three"] = {name: np.concatenate([tested[mishap][name] for mishap in SETS]) for name in LEVERS}
        for mishap, fell in tested.items():
            out[str(level)].setdefault(mishap, {}).update(paired(fell, rng))
    return out


def run_stage(record_fn: Callable[..., Any], tables_fn: Callable[[], dict[str, Any]], path: Path, args: Sequence[Any] | list[Any]) -> None:
    """Dispatch CLI args to either record a single part or aggregate summary JSON to `path`."""
    if args:
        record_fn(*args)
    else:
        text = json.dumps(tables_fn(), indent=1)
        path.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    run_stage(record, tables, OUT, [float(arg) for arg in sys.argv[1:2]])
