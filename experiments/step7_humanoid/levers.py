"""Stage C of acting on an alarm: why do so few falls change? See experiments/step7_humanoid/NOTES.md.

The runs of stage A again (same seeds, so the same alarm states), with three questions:
- Is a changed outcome only the luck of a near-fall? Three dummy levers move the command by a thousandth.
- Is the lever too weak? More commands, a longer and a shorter hold, a faster and a slower gait clock, stiffer joints, a crouch.
- Does the alarm come too late? Some levers also start 0.02 s and 0.1 s after the mishap strikes, which no alarm here can do.

Run from the repo root, after experiments/step7_humanoid/branch.py, one mishap per process:  .venv/Scripts/python.exe -I experiments/step7_humanoid/levers.py push
(or some of its strengths:  ... levers.py weak 0.1)
Then, for experiments/step7_humanoid/results/levers.json:  .venv/Scripts/python.exe -I experiments/step7_humanoid/levers.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))          # -I leaves this folder off the path
from catch.score import first_alarm
from branch import FIRST_SEED, HORIZON, LOGGED, RUNS, SETS, STATES, known
from learn import compare
from run import calibration, scores, share
from walker import CTRL_HZ, DECIMATION, SECONDS, Episode, Walker, fallen

DATA, OUT = Path("data/humanoid/levers"), Path("experiments/step7_humanoid/results/levers.json")


def with_it(gain, limit=1.0):
    """The command becomes gain x the pelvis velocity (forward, sideways), no turn. Training drew commands from -1 to 1."""
    return lambda cmd, v: np.float32([*np.clip(gain * v[:2], -limit, limit), 0])


def lever(command=lambda cmd, v: cmd, tempo=1.0, stiffness=1.0, crouch=0.0, hold_s=1.0, ease_s=0.0) -> tuple:
    """ease_s: after its hold the lever goes back to normal in a straight line over this long. Without it the lever is let go in one step, and has no sixth part."""
    return (command, round(tempo * DECIMATION), stiffness, crouch, round(hold_s * CTRL_HZ)) + ((round(ease_s * CTRL_HZ),) if ease_s else ())


LEVERS = {"carry_on": lever(),
          **{f"dummy_{k}": lever(lambda cmd, v, k=k: cmd + np.float32(1e-3) * np.eye(3, dtype=np.float32)[k]) for k in range(3)},
          "stop": lever(lambda cmd, v: 0 * cmd),
          "against_half": lever(with_it(-0.5)), "with_it_half": lever(with_it(0.5)), "with_it": lever(with_it(1)), "with_it_to_2": lever(with_it(1, limit=2)),
          "with_it_half_s": lever(with_it(1), hold_s=0.5), "with_it_2_s": lever(with_it(1), hold_s=2),
          "quick_steps": lever(tempo=1.5), "slow_steps": lever(tempo=0.5), "with_it_quick": lever(with_it(1), tempo=1.5), "with_it_quicker": lever(with_it(1), tempo=2),
          "stiff": lever(stiffness=1.5), "with_it_stiff": lever(with_it(1), stiffness=1.5),
          "crouch": lever(crouch=1.0), "with_it_crouch": lever(with_it(1), crouch=1.0)}
EARLY = ("carry_on", "dummy_0", "stop", "with_it", "quick_steps", "with_it_quick", "with_it_stiff", "with_it_crouch")
STARTS = (1, 5)                 # rows after the mishap strikes at which the early levers start: 0.02 s and 0.1 s


def true_velocity(walker):
    """The pelvis velocity in its own frame (body 1), from the simulator as stage A read it. Only right straight after a step:
    restoring a saved state does not restore the simulator's derived orientation."""
    return walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]


def steps(run, lever, v, cmd):
    """The run's next 5 s of rows with the lever held, then let go. cmd: the run's own command, which returns when the lever is let go."""
    command, tempo, stiffness, crouch, hold, *ease = lever
    walker, normal = run.walker, (cmd, DECIMATION, 1.0, 0.0)
    for row in range(HORIZON):
        on = 1 if row < hold else max(0, 1 - (row - hold + 1) / ease[0]) if ease else 0          # how much of the lever is on
        held = (command(cmd, v), tempo, stiffness, crouch) if on else normal
        walker.cmd, walker.tempo, walker.stiffness, walker.crouch = held if on in (0, 1) else [n + on * (h - n) for h, n in zip(held, normal)]
        yield run.step()


def branch(run, levers, v):
    """Seconds to the fall under each of the levers from where the run stands, nan without one in 5 s. The run is left where it was.

    v: the pelvis velocity in its own frame that the levers read."""
    walker = run.walker
    saved, cmd = run.save(), walker.cmd
    fall_s = np.full(len(levers), np.nan)
    for i, lever in enumerate(levers):
        run.load(saved)
        for row, now in enumerate(steps(run, lever, v, cmd)):
            if fallen(now["height"], now["tilt"], walker.fall_height):
                fall_s[i] = (row + 1) / CTRL_HZ
                break
    run.load(saved)
    return fall_s


def alarm_state(walker, seed, mishap, strength, expected, threshold):
    """A run up to its first contact-mismatch alarm, as in stage A, branching on the way at each early start. None if no alarm comes."""
    run, rows, alarm, early = Episode(walker, seed, mishap, strength), [], None, np.full((len(STARTS), len(EARLY)), np.nan)
    reached = np.zeros(len(STARTS), dtype=bool)
    while alarm is None and len(rows) < SECONDS * CTRL_HZ:
        rows.append(run.step())
        v = true_velocity(walker)
        if run.row - run.at in STARTS:
            n = STARTS.index(run.row - run.at)
            early[n], reached[n] = branch(run, [LEVERS[name] for name in EARLY], v), True
        mismatch = scores({k: np.array([[r[k] for r in rows]]) for k in LOGGED}, expected)["mismatch"][0]
        alarm = first_alarm(mismatch, threshold["mismatch"])
    if alarm is None:
        return None
    return {"x": known(rows[-1], walker.cmd, mismatch[-1], expected), "fall_s": branch(run, LEVERS.values(), v), "early": early, "early_reached": reached,
            "seed": seed, "strength": strength, "alarm_row": alarm, "mishap_row": run.at, "tilt": rows[-1]["tilt"]}


def cells(mishaps=tuple(SETS)):
    """(mishap, strength, first seed) of every stage A set, in stage A's order."""
    seed = FIRST_SEED
    for mishap, strengths in SETS.items():
        for strength in strengths:
            if mishap in mishaps:
                yield mishap, strength, seed
            seed += RUNS[mishap]


def record(mishap, *only):
    walker, (expected, threshold, _, _) = Walker(), calibration()
    DATA.mkdir(parents=True, exist_ok=True)
    for _, strength, seed in cells((mishap,)):
        path = DATA / f"{mishap}_{strength}.npz"
        if not path.exists() and (not only or str(strength) in only):
            states = [alarm_state(walker, seed + i, mishap, strength, expected, threshold) for i in range(RUNS[mishap])]
            states = [s for s in states if s]
            np.savez(path, **{k: np.array([s[k] for s in states]) for k in states[0]})
            print(path, len(states), flush=True)


def tables() -> dict:
    names, rng, out = list(LEVERS), np.random.default_rng(0), {}
    real = [n for n in names[1:] if not n.startswith("dummy")]
    for mishap in SETS:
        sets = [(dict(np.load(DATA / f"{mishap}_{s}.npz")), dict(np.load(STATES / f"{mishap}_{s}.npz"))) for _, s, _ in cells((mishap,))]
        for new, old in sets:           # the same alarm states and the same outcomes as stage A, to the row
            assert np.array_equal(new["alarm_row"], old["alarm_row"]) and np.array_equal(new["x"], old["x"])
            assert np.array_equal(new["fall_s"][:, [0, names.index("stop"), names.index("with_it")]], old["fall_s"][:, :3], equal_nan=True)
        d = {k: np.concatenate([new[k] for new, _ in sets]) for k in ("fall_s", "early", "early_reached")}
        fell = dict(zip(names, ~np.isnan(d["fall_s"]).T))
        carry, dummies = fell["carry_on"], np.array([fell[f"dummy_{k}"] for k in range(3)])
        best3 = sorted(real, key=lambda n: fell[n].sum())[:3]
        out[mishap] = {"alarm_states": len(carry), "falls_carry_on": int(carry.sum()),
                       "at_the_alarm": {n: {"falls": int(fell[n].sum())} | compare(fell[n], carry, rng) for n in names[1:]},
                       "a_dummy_changes_the_outcome": share((dummies != carry).any(axis=0)),
                       "falls_with_the_best_of_the_3_dummies": int((dummies & carry).all(axis=0).sum()),
                       "best_3_real_levers_by_hindsight": best3, "falls_with_the_best_of_those_3": int((np.array([fell[n] for n in best3]) & carry).all(axis=0).sum()),
                       "falls_with_the_best_of_every_real_lever": int((np.array([fell[n] for n in real]) & carry).all(axis=0).sum()),
                       "falls_under_every_real_lever_as_a_share_of_falls": share(np.array([fell[n] for n in real]).all(axis=0)[carry])}
        for n, rows in enumerate(STARTS):
            there = d["early_reached"][:, n]
            early = dict(zip(EARLY, ~np.isnan(d["early"][there, n]).T))
            out[mishap][f"started_{rows / CTRL_HZ}_s_after_the_mishap"] = {
                "states": int(there.sum()), "falls_carry_on": int(early["carry_on"].sum()),
                "falls_with_the_best_of_every_early_lever": int(np.array(list(early.values())).all(axis=0).sum()),
                **{name: {"falls": int(early[name].sum())} | compare(early[name], early["carry_on"], rng) for name in EARLY[1:]},
                "same_levers_at_the_alarm_on_these_states": {name: int(fell[name][there].sum()) for name in EARLY}}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        OUT.write_text(json.dumps(tables(), indent=1))
        print(OUT.read_text())
