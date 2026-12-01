"""Stage C of acting on an alarm: why do so few falls change? See report/notes.md.

The runs of stage A again (same seeds, so the same alarm states), with three questions:
- Is a changed outcome only the luck of a near-fall? Three dummy levers move the command by a thousandth.
- Is the lever too weak? More commands, a longer and a shorter hold, a faster and a slower gait clock, stiffer joints, a crouch.
- Does the alarm come too late? Some levers also start 0.02 s and 0.1 s after the mishap strikes, which no alarm here can do.

Run from the repo root, after robot/branch.py, one mishap per process:  .venv/Scripts/python.exe -I robot/levers.py push
(or some of its strengths:  ... levers.py weak 0.1)
Then, for results/levers.json:  .venv/Scripts/python.exe -I robot/levers.py
"""

import json
import sys
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np

from robot.branch import FIRST_SEED, HORIZON, LOGGED, RUNS, SETS, STATES, known
from robot.checkpoint import load_npz, save_npz_atomic
from robot.learn import compare
from robot.paths import DATA, RESULTS
from robot.run import calibration, scores, share
from robot.support.score import first_alarm
from robot.walker import CTRL_HZ, DECIMATION, SECONDS, Episode, Walker, fallen

DATA_DIR, OUT = DATA / "levers", RESULTS / "levers.json"
# Preserve legacy module attribute `DATA` expected by external callers if any
LEVERS_DATA = DATA_DIR


def with_it(gain: np.ndarray | float, limit: float = 1.0) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The command becomes gain x the pelvis velocity (forward, sideways), no turn. Training drew commands from -1 to 1."""
    return lambda cmd, v: np.array([*np.clip(gain * v[:2], -limit, limit), 0.0], dtype=np.float32)


def lever(
    command: Callable[[np.ndarray, np.ndarray], np.ndarray] = lambda cmd, v: cmd,
    tempo: float = 1.0,
    stiffness: float = 1.0,
    crouch: float = 0.0,
    hold_s: float = 1.0,
    ease_s: float = 0.0,
) -> tuple[Any, ...]:
    """ease_s: after its hold the lever goes back to normal in a straight line over this long. Without it the lever is let go in one step, and has no sixth part."""
    return (command, round(tempo * DECIMATION), stiffness, crouch, round(hold_s * CTRL_HZ)) + (
        (round(ease_s * CTRL_HZ),) if ease_s else ()
    )


LEVERS = {
    "carry_on": lever(),
    **{f"dummy_{k}": lever(lambda cmd, v, k=k: cmd + np.float32(1e-3) * np.eye(3, dtype=np.float32)[k]) for k in range(3)},
    "stop": lever(lambda cmd, v: 0 * cmd),
    "against_half": lever(with_it(-0.5)),
    "with_it_half": lever(with_it(0.5)),
    "with_it": lever(with_it(1)),
    "with_it_to_2": lever(with_it(1, limit=2)),
    "with_it_half_s": lever(with_it(1), hold_s=0.5),
    "with_it_2_s": lever(with_it(1), hold_s=2),
    "quick_steps": lever(tempo=1.5),
    "slow_steps": lever(tempo=0.5),
    "with_it_quick": lever(with_it(1), tempo=1.5),
    "with_it_quicker": lever(with_it(1), tempo=2),
    "stiff": lever(stiffness=1.5),
    "with_it_stiff": lever(with_it(1), stiffness=1.5),
    "crouch": lever(crouch=1.0),
    "with_it_crouch": lever(with_it(1), crouch=1.0),
}
EARLY = ("carry_on", "dummy_0", "stop", "with_it", "quick_steps", "with_it_quick", "with_it_stiff", "with_it_crouch")
STARTS = (1, 5)                 # rows after the mishap strikes at which the early levers start: 0.02 s and 0.1 s


def true_velocity(walker: Walker) -> np.ndarray:
    """The pelvis velocity in its own frame (body 1), from the simulator as stage A read it. Only right straight after a step:
    restoring a saved state does not restore the simulator's derived orientation."""
    return walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]


def steps(
    run: Any,
    choice: tuple[Any, ...],
    v: np.ndarray,
    cmd: np.ndarray,
    horizon: int | None = None,
    *,
    observe: bool = True,
) -> Iterator[dict[str, Any]]:
    """The run's next `horizon` rows with the lever held, then let go. cmd: the run's own command, which returns when the lever is let go.

    horizon: control steps to watch. Omitted, the module's own 5 s. A caller passes its own watch; this does not change HORIZON."""
    command, tempo, stiffness, crouch, hold, *ease = choice
    walker, normal = run.walker, (cmd, DECIMATION, 1.0, 0.0)
    for row in range(HORIZON if horizon is None else horizon):
        on = 1 if row < hold else max(0, 1 - (row - hold + 1) / ease[0]) if ease else 0          # how much of the lever is on
        held = (command(cmd, v), tempo, stiffness, crouch) if on else normal
        if on in (0, 1):
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = held
        else:
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = [n + on * (h - n) for h, n in zip(held, normal, strict=True)]
        yield run.step() if observe else run.step(observe=False)


def branch(
    run: Any,
    levers: Iterable[tuple[Any, ...]],
    v: np.ndarray,
    horizon: int | None = None,
    *,
    on_fall: Callable[[int, dict[str, Any]], None] | None = None,
) -> np.ndarray:
    """Seconds to the fall under each of the levers from where the run stands, nan without one inside the watch. The run is left where it was.

    v: the pelvis velocity in its own frame that the levers read. horizon: control steps to watch, the module's own 5 s when omitted."""
    walker = run.walker
    saved, cmd = run.save(), walker.cmd
    lever_list = list(levers)
    fall_s = np.full(len(lever_list), np.nan)
    try:
        for i, choice in enumerate(lever_list):
            run.load(saved)
            for row, now in enumerate(steps(run, choice, v, cmd, horizon, observe=False)):
                if fallen(now["height"], now["tilt"], walker.fall_height):
                    fall_s[i] = (row + 1) / CTRL_HZ
                    if on_fall is not None:
                        on_fall(i, now)
                    break
    finally:
        run.load(saved)
    return fall_s


def alarm_state(
    walker: Walker,
    seed: int,
    mishap: str | None,
    strength: float | None,
    expected: np.ndarray,
    threshold: dict[str, float],
) -> dict[str, Any] | None:
    """A run up to its first contact-mismatch alarm, as in stage A, branching on the way at each early start. None if no alarm comes."""
    run, rows, alarm, early = Episode(walker, seed, mishap, strength), [], None, np.full((len(STARTS), len(EARLY)), np.nan)
    reached = np.zeros(len(STARTS), dtype=bool)
    mismatch = np.empty(0)
    v = np.zeros(3)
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
    return {
        "x": known(rows[-1], walker.cmd, float(mismatch[-1]), expected),
        "fall_s": branch(run, LEVERS.values(), v),
        "early": early,
        "early_reached": reached,
        "seed": seed,
        "strength": strength,
        "alarm_row": alarm,
        "mishap_row": run.at,
        "tilt": rows[-1]["tilt"],
    }


def cells(mishaps: tuple[str, ...] = tuple(SETS)) -> Iterator[tuple[str, float, int]]:
    """(mishap, strength, first seed) of every stage A set, in stage A's order."""
    seed = FIRST_SEED
    for mishap, strengths in SETS.items():
        for strength in strengths:
            if mishap in mishaps:
                yield mishap, strength, seed
            seed += RUNS[mishap]


def record(mishap: str, *only: str) -> None:
    """Record Stage C alarm states and early branches for `mishap`."""
    walker, (expected, threshold, _, _) = Walker(), calibration()
    for _, strength, seed in cells((mishap,)):
        target = DATA_DIR / f"{mishap}_{strength}.npz"
        if not target.exists() and (not only or str(strength) in only):
            states = [alarm_state(walker, seed + i, mishap, strength, expected, threshold) for i in range(RUNS[mishap])]
            kept = [s for s in states if s]
            save_npz_atomic(target, {k: np.array([s[k] for s in kept]) for k in kept[0]})
            print(target, len(kept), flush=True)


def tables() -> dict[str, Any]:
    """Compute Stage C lever comparison and early-start summary tables."""
    names, rng, out = list(LEVERS), np.random.default_rng(0), {}
    real = [n for n in names[1:] if not n.startswith("dummy")]
    for mishap in SETS:
        sets = [(load_npz(DATA_DIR / f"{mishap}_{s}.npz"), load_npz(STATES / f"{mishap}_{s}.npz")) for _, s, _ in cells((mishap,))]
        for new, old in sets:           # the same alarm states and the same outcomes as stage A, to the row
            assert np.array_equal(new["alarm_row"], old["alarm_row"]) and np.array_equal(new["x"], old["x"])
            assert np.array_equal(new["fall_s"][:, [0, names.index("stop"), names.index("with_it")]], old["fall_s"][:, :3], equal_nan=True)
        d = {k: np.concatenate([new[k] for new, _ in sets]) for k in ("fall_s", "early", "early_reached")}
        fell = dict(zip(names, ~np.isnan(d["fall_s"]).T, strict=True))
        carry, dummies = fell["carry_on"], np.array([fell[f"dummy_{k}"] for k in range(3)])
        best3 = sorted(real, key=lambda n: int(fell[n].sum()))[:3]
        out[mishap] = {
            "alarm_states": len(carry),
            "falls_carry_on": int(carry.sum()),
            "at_the_alarm": {n: {"falls": int(fell[n].sum())} | compare(fell[n], carry, rng) for n in names[1:]},
            "a_dummy_changes_the_outcome": share((dummies != carry).any(axis=0)),
            "falls_with_the_best_of_the_3_dummies": int((dummies & carry).all(axis=0).sum()),
            "best_3_real_levers_by_hindsight": best3,
            "falls_with_the_best_of_those_3": int((np.array([fell[n] for n in best3]) & carry).all(axis=0).sum()),
            "falls_with_the_best_of_every_real_lever": int((np.array([fell[n] for n in real]) & carry).all(axis=0).sum()),
            "falls_under_every_real_lever_as_a_share_of_falls": share(np.asarray(np.array([fell[n] for n in real]).all(axis=0))[carry]),
        }
        for n, rows in enumerate(STARTS):
            there = d["early_reached"][:, n]
            early = dict(zip(EARLY, ~np.isnan(d["early"][there, n]).T, strict=True))
            out[mishap][f"started_{rows / CTRL_HZ}_s_after_the_mishap"] = {
                "states": int(there.sum()),
                "falls_carry_on": int(early["carry_on"].sum()),
                "falls_with_the_best_of_every_early_lever": int(np.array(list(early.values())).all(axis=0).sum()),
                **{name: {"falls": int(early[name].sum())} | compare(early[name], early["carry_on"], rng) for name in EARLY[1:]},
                "same_levers_at_the_alarm_on_these_states": {name: int(fell[name][there].sum()) for name in EARLY},
            }
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        OUT.write_text(json.dumps(tables(), indent=1), encoding="utf-8")
        print(OUT.read_text(encoding="utf-8"))
