"""Stage E of acting on an alarm: do the velocity alarm and stage D's proven lever survive sensor noise? See NOTES.md.

At each level a share of the noise the policy was trained with (walker.NOISE) is in every reading, the policy's and the alarm's.
Per level: mishap-free runs give the alarm its threshold, as in stage 2; then fresh runs with one mishap each go to their first
velocity alarm, and from the state there carry on, the dummy and the lever are tried, all three under the same noise to come.

Record, one level per process:                  .venv/Scripts/python.exe -I experiments/step7_humanoid/noise.py 0.5
Then, for results/noise.json:                   .venv/Scripts/python.exe -I experiments/step7_humanoid/noise.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]        # -I leaves this folder and the repo root off the path
from catch.score import held_maxima
from branch import SETS
from decide import LEVERS as STAGE_D, alarm_state
from learn import compare
from run import CALIBRATE, FIT, calibration, quartiles, share
from walker import CTRL_HZ, FALL_HEIGHT, Walker, episode, fallen

DATA, OUT = Path("data/humanoid/noise"), Path(__file__).with_name("results") / "noise.json"
LEVELS = (0.0, 0.25, 0.5, 1.0)
LEVERS = {name: STAGE_D[name] for name in ("carry_on", "dummy_0", "with_it_half_stiff")}       # the last is the lever stage D's practice proved
QUIET_RUNS, TEST_RUNS, FIRST_SEED = 350, 100, 20_000        # mishap-free runs on stage 2's seeds; test seeds no stage has used


def logs(walker, path, seeds, mishap=None, strength=None) -> dict:
    """The logs of one run per seed: recorded once, then read."""
    if not path.exists():
        runs = [episode(walker, seed, mishap, strength) for seed in seeds]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{k: np.array([r[k] for r in runs]) for k in runs[0]})
    return dict(np.load(path))


def quiet(walker, level) -> dict:
    """The level's mishap-free logs."""
    return logs(walker, DATA / str(level) / "normal.npz", range(QUIET_RUNS))


def record(level):
    walker = Walker(noise=level)
    expected, threshold, _, _ = calibration(quiet(walker, level))
    seed = FIRST_SEED
    for mishap, strengths in SETS.items():
        for strength in strengths:
            path = DATA / str(level) / f"{mishap}_{strength}.npz"
            if not path.exists():
                states = [alarm_state(walker, seed + i, mishap, strength, expected, threshold, LEVERS) for i in range(TEST_RUNS)]
                np.savez(path, **{k: np.array([s[k] for s in states]) for k in states[0]})
                print(level, path.name, flush=True)
            seed += TEST_RUNS


def alarm_on_quiet_runs(normal, fall_height=FALL_HEIGHT) -> dict:
    """The velocity alarm's threshold from mishap-free runs, and its false alarms on those that did not set it."""
    _, threshold, _, score = calibration(normal)
    return {"threshold_m_per_s": threshold["velocity"], "false_alarms_fresh_mishap_free": share(held_maxima(score["velocity"][FIT + CALIBRATE:]) > threshold["velocity"]),
            "mishap_free_runs_that_fell": int(fallen(normal["height"], normal["tilt"], fall_height).any(axis=1).sum())}


def alarm_states(sets, levers=LEVERS) -> tuple:
    """Of recorded test sets: per lever, whether each alarm state fell under it; and what the alarm did."""
    d = {k: np.concatenate([c[k] for c in sets]) for k in ("alarm_row", "mishap_row", "fall_s", "fell_unwarned")}
    warned = d["alarm_row"] >= 0
    late = (d["alarm_row"] - d["mishap_row"])[warned]
    return dict(zip(levers, ~np.isnan(d["fall_s"][warned]).T)), {
        "runs": len(warned), "alarm_states": int(warned.sum()), "falls_without_an_alarm": int(d["fell_unwarned"].sum()),
        "alarm_before_the_mishap": int((late < 0).sum()), "alarm_s_after_the_mishap": quartiles((late[late >= 0] + 1) / CTRL_HZ)}


def paired(fell, rng) -> dict:
    """Falls under each lever on the same states, and each lever against carry on."""
    return {"falls": {name: int(f.sum()) for name, f in fell.items()},
            "against_carry_on": {name: compare(f, fell["carry_on"], rng) for name, f in fell.items() if name != "carry_on"}}


def tables() -> dict:
    rng, out = np.random.default_rng(0), {}
    for level in LEVELS:
        out[str(level)], tested = alarm_on_quiet_runs(quiet(None, level)), {}
        for mishap, strengths in SETS.items():
            tested[mishap], out[str(level)][mishap] = alarm_states([dict(np.load(DATA / str(level) / f"{mishap}_{s}.npz")) for s in strengths])
        tested["all_three"] = {name: np.concatenate([tested[mishap][name] for mishap in SETS]) for name in LEVERS}
        for mishap, fell in tested.items():
            out[str(level)].setdefault(mishap, {}).update(paired(fell, rng))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(float(sys.argv[1]))
    else:
        OUT.write_text(json.dumps(tables(), indent=1))
        print(OUT.read_text())
