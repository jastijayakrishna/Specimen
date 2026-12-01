"""Stage I of acting on an alarm: the robot finds its own response. See report/notes.md.

Until now a person wrote the candidate levers and practice chose among them. Here the robot is given only the knobs. A response
is a point in a box: how much of the felt velocity becomes the walking command (forward, sideways), the gait clock's pace, the
joint-torque factor, how long all that is held and how long it eases back. A practice is 2,000 pushes with one try per alarm:
1,500 of search, then 500 that alternate the search's finalist with do nothing and alone decide whether it is adopted.
Each robot practises three times. Its three finalists are then measured on test pushes beside the hand-written levers.

Record, one practice per process:               .venv/Scripts/python.exe -I robot/self_found.py g1 0       (and: g1 1, g1 2, h1 0, h1 1, h1 2)
then one test strength per process:             .venv/Scripts/python.exe -I robot/self_found.py g1 test 1.5        (and: 2.0, 2.5; h1 test 1.0, 1.5, 2.0)
the same test watched 10 s after the alarm:      .venv/Scripts/python.exe -I robot/self_found.py g1 test 1.5 10     (into watched_10_s/)
Then, for results/self_found.json:              .venv/Scripts/python.exe -I robot/self_found.py
"""

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import betaincinv
from scipy.stats import fisher_exact

from robot import h1, sideways
from robot.checkpoint import append_csv_row, load_npz
from robot.decide import LEVERS as STAGE_D
from robot.decide import alarm_state, recorded
from robot.learn import compare
from robot.levers import lever, with_it
from robot.noise import alarm_states, paired, run_stage
from robot.paths import DATA as DATA_ROOT
from robot.paths import RESULTS
from robot.practice import ROBOTS as STAGE_G
from robot.practice import alarm_of, pick, saved, tally
from robot.walker import CTRL_HZ, Walker

OUT = RESULTS / "self_found.json"
KNOBS = ("forward", "sideways", "clock", "torques", "hold_s", "ease_s")
BOX = np.array([(0, 1.5), (0, 1.5), (1, 2.5), (1, 2), (0.5, 3), (0, 1)]).T         # each knob's lowest and highest value
SEARCH, CONFIRM = 1500, 500                 # tries of a practice: the search, then the confirmation
RESPONSES, GENERATION, STEP = 16, 250, 0.1  # responses in play; tries between two changes of them; a changed copy's step, as a share of each knob's range
CONTROL, ENOUGH, PRACTICES = 5, 40, 3       # every fifth search try is do nothing; tries a finalist needs; practices per robot
# Per robot: where its data goes, its first practice seed (each practice takes the next 2,000), the hand-written choices tried
# beside its own on the test, and the test sets {push: (each run's strength, first seed)}. The G1's are stage H's test sets.
ROBOTS: dict[str, tuple[Path, int, dict[str, Any], dict[float, tuple[np.ndarray, int]]]] = {
    "g1": (DATA_ROOT / "self_found", 110_000, {name: sideways.LEVERS[name] for name in ("carry_on", "dummy_0", "baseline", "quicker")}, {v: sideways.SETS[f"test_{v}"] for v in STAGE_G["g1"][4]}),
    "h1": (h1.DATA / "self_found", 120_000, {name: STAGE_D[name] for name in ("carry_on", "dummy_0", "with_it_quick")}, {v: (np.full(sideways.RUNS, v), 130_000 + n * sideways.RUNS) for n, v in enumerate(STAGE_G["h1"][4])}),
}


def response(knobs: np.ndarray | list[float]) -> tuple[Any, ...]:
    """The lever of a point in the box. Do nothing has no knobs (nan): the lever that changes nothing."""
    if np.isnan(knobs[0]):
        return lever()
    forward, side, clock, torques, hold_s, ease_s = map(float, knobs)
    return lever(with_it(np.array([forward, side])), clock, torques, hold_s=hold_s, ease_s=round(ease_s * CTRL_HZ) / CTRL_HZ)


def population(rows: np.ndarray, seed: int, generation: int = GENERATION, search: int = SEARCH) -> tuple[np.ndarray, np.ndarray]:
    """Every response a search has had after the tries `rows`, [response, knob] with do nothing as row 0, and which 16 are in play.

    It starts from 16 points drawn evenly from the box. After every 250 tries the half with the lower chance of no fall (posterior
    mean) goes, and each of the others adds a copy of itself with every knob moved by a random step, clipped to the box."""
    rng = np.random.default_rng([seed, 4])
    knobs, alive = np.vstack([np.full(len(KNOBS), np.nan), rng.uniform(BOX[0], BOX[1], (RESPONSES, len(KNOBS)))]), np.arange(1, RESPONSES + 1)
    for n in range(generation, min(len(rows), search - 1) + 1, generation):
        tries, up = tally(rows[:n], len(knobs))
        keep = alive[np.argsort(-(1 + up[alive]) / (2 + tries[alive]), kind="stable")[:RESPONSES // 2]]
        alive = np.concatenate([keep, len(knobs) + np.arange(len(keep))])
        knobs = np.vstack([knobs, np.clip(knobs[keep] + STEP * (BOX[1] - BOX[0]) * rng.normal(size=(len(keep), len(KNOBS))), *BOX)])
    return knobs, alive


def finalist(tries: np.ndarray, up: np.ndarray) -> int:
    """The one response a search sends to confirmation: of those tried at least 40 times, the one whose chance of no fall has the
    highest 5th percentile (flat prior). 0, do nothing, when none was tried that often."""
    low = np.where(tries >= ENOUGH, betaincinv(1 + up, 1 + tries - up, 0.05), 0)
    low[0] = 0
    return int(np.argmax(low))


def practise(
    outcome: Callable[[int, float, int, np.ndarray], tuple[int, int, float]],
    seed: int,
    pushes: tuple[float, float],
    rows: np.ndarray,
    tries: int = SEARCH + CONFIRM,
) -> Iterator[np.ndarray]:
    """A practice carried on from its tries so far, `rows`, up to try number `tries`: each new try's row, as stage G saved it.

    outcome(the try's seed, its push, its response's number and knobs): the alarm row, the push row and the seconds to the fall.
    Search: Thompson sampling over do nothing and the 16 responses in play, every fifth try given to do nothing. Confirmation: the
    finalist and do nothing in turn. A try's response depends only on the practice's seed and the tries before it."""
    strengths, start = np.random.default_rng([seed, 3]).uniform(*pushes, SEARCH + CONFIRM), len(rows)
    rows = np.vstack([rows, np.empty((max(0, tries - start), 6))])
    knobs = np.empty((0, len(KNOBS)))
    arms = np.empty(0, dtype=int)
    tried = np.empty(0, dtype=int)
    up = np.empty(0, dtype=int)
    final = 0
    for i in range(start, tries):
        if i in (start, SEARCH) or (i < SEARCH and i % GENERATION == 0):
            knobs, alive = population(rows[:i], seed)
            arms = np.concatenate([[0], alive])
            tried, up = tally(rows[:min(i, SEARCH)], len(knobs))
            if i >= SEARCH:
                final = finalist(tried, up)
        if i < SEARCH:
            choice = int(arms[pick(i, tried[arms], up[arms], np.random.default_rng([seed + i, 2]), CONTROL)])
        else:
            choice = 0 if i % 2 else final
        rows[i] = [seed + i, strengths[i], choice, *outcome(seed + i, float(strengths[i]), choice, knobs[choice])]
        if i < SEARCH and rows[i, 3] >= 0:
            tried[choice] += 1
            up[choice] += int(np.isnan(rows[i, 5]))
        yield rows[i]


def practised(
    walker: Walker,
    path: Path,
    seed: int,
    pushes: tuple[float, float],
    expected: np.ndarray,
    threshold: dict[str, float],
    tries: int = SEARCH + CONFIRM,
    horizon: int | None = None,
) -> None:
    """A practice on the simulator, each try appended to `path` as it ends. Started again, it carries on from the saved tries."""
    def outcome(trial_seed: int, strength: float, choice: int, knobs: np.ndarray) -> tuple[int, int, float]:
        state = alarm_state(walker, trial_seed, "push", strength, expected, threshold, {choice: response(knobs)}, horizon)
        return state["alarm_row"], state["mishap_row"], float(state["fall_s"][0].item())

    for row in practise(outcome, seed, pushes, saved(path, repair=True), tries):
        append_csv_row(path, row)


def verdict(rows: np.ndarray, seed: int) -> dict[str, Any]:
    """What a finished practice says: its finalist's knobs, the finalist's and do nothing's [no falls, tries] in the search and in the
    confirmation, and whether the finalist is adopted: fewer falls than do nothing in the confirmation, one-sided p < 0.05 (Fisher's exact test)."""
    knobs, _ = population(rows, seed)
    tallies = [tally(part, len(knobs)) for part in (rows[:SEARCH], rows[SEARCH:])]
    final = finalist(*tallies[0])
    search, confirmation = ({name: [int(up[j]), int(tries[j])] for name, j in (("finalist", final), ("do_nothing", 0))} for tries, up in tallies)
    p = float(fisher_exact([[tries - up, up] for up, tries in confirmation.values()], alternative="less").pvalue)  # type: ignore[attr-defined]
    return {
        "knobs": dict(zip(KNOBS, knobs[final].tolist(), strict=True)),
        "no_fall_of_tries_in_search": search,
        "no_fall_of_tries_in_confirmation": confirmation,
        "fisher_p": p,
        "adopted": p < 0.05,
    }


def found(robot: str, practice: int) -> dict[str, Any]:
    """The verdict of one of the robot's recorded practices, and what the practice cost."""
    data, seed, _, _ = ROBOTS[robot]
    rows, seed = saved(data / f"practice_{practice}.csv"), seed + practice * (SEARCH + CONFIRM)
    assert len(rows) == SEARCH + CONFIRM
    return verdict(rows, seed) | {
        "first_seed": seed,
        "tries_with_no_alarm": int((rows[:, 3] < 0).sum()),
        "falls_in_practice": int((~np.isnan(rows[:, 5])).sum()),
    }


def record(robot: str, part: str, strength: str | float | None = None, watch_s: str | int | None = None) -> None:
    """Record one Stage I practice run or test push strength cohort."""
    data, seed, references, tests = ROBOTS[robot]
    horizon = int(watch_s) * CTRL_HZ if watch_s else None
    if watch_s:
        data = data / f"watched_{watch_s}_s"
    walker, (expected, threshold) = Walker(robot), alarm_of(robot)
    data.mkdir(parents=True, exist_ok=True)
    if part != "test":
        practised(walker, data / f"practice_{part}.csv", seed + int(part) * (SEARCH + CONFIRM), STAGE_G[robot][2], expected, threshold, horizon=horizon)
        return
    assert strength is not None
    levers = references | {f"self_found_{n}": response(list(found(robot, n)["knobs"].values())) for n in range(PRACTICES)}
    strengths, test_seed = tests[float(strength)]
    if robot == "g1":           # stage D's recorder keeps x, what the robot knows at the alarm, to hold against stage H's
        recorded(walker, data / f"test_{strengths[0]}.npz", "push", strengths, test_seed, expected, threshold, levers, horizon)
    else:                       # stage F's does not: a run of the H1 with no alarm would have an x of another length
        h1.tested(walker, data / f"test_{strengths[0]}.npz", test_seed, float(strengths[0]), expected, threshold, levers, len(strengths), horizon)


def tables() -> dict[str, Any]:
    """Compute Stage I search and paired test summary tables."""
    rng, out = np.random.default_rng(0), {}
    for robot, (data, _, references, tests) in ROBOTS.items():
        own = {f"self_found_{n}": found(robot, n) for n in range(PRACTICES)}
        sets = h1.with_pooled({str(v): data / f"test_{v}.npz" for v in tests})
        for v, (new,) in list(sets.items())[:-1] if robot == "g1" else ():        # the same alarm states, and the same outcomes of the hand-written choices, as stage H recorded
            old = load_npz(sideways.DATA / f"test_{v}.npz")
            assert all(np.array_equal(new[k], old[k]) for k in ("seed", "strength", "mishap_row", "alarm_row", "x"))
            assert np.array_equal(new["fall_s"][:, :len(references)], old["fall_s"][:, [list(sideways.LEVERS).index(name) for name in references]], equal_nan=True)
        out[robot] = {"practices": own}
        fell: dict[str, np.ndarray] = {}
        for name, recorded_sets in sets.items():
            fell, out[robot][name] = alarm_states(recorded_sets, references | own)
            out[robot][name] |= paired(fell, rng)
        best = min(list(references)[2:], key=out[robot]["pooled"]["falls"].get)         # the hand-written lever with fewest falls on these states, picked with hindsight
        for name, said in own.items():                  # fell is now that of the pooled states, the last of the sets
            said["test"] = {"against_do_nothing": out[robot]["pooled"]["against_carry_on"][name], f"against_{best}": compare(fell[name], fell[best], rng)}
        watched = [load_npz(data / "watched_10_s" / f"test_{v}.npz") for v in tests]       # the same states, outcomes read 10 s after the alarm
        fell10, out[robot]["watched_10_s"] = alarm_states(watched, references | own)
        watch_rng = np.random.default_rng(1)        # its own generator, so the 5 s numbers above stay as they were
        out[robot]["watched_10_s"] |= paired(fell10, watch_rng) | {f"against_{best}": {name: compare(fell10[name], fell10[best], watch_rng) for name in own}}
        adopted = {name: said["test"]["against_do_nothing"] for name, said in own.items() if said["adopted"]}
        out[robot] |= {
            "adopted_and_more_falls_than_do_nothing_on_the_test": [name for name, c in adopted.items() if c["difference_in_fall_rate"] > 0],
            "success": len(adopted) >= 2 and all(c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < 0.05 for c in adopted.values()),
        }
    return out


if __name__ == "__main__":
    run_stage(record, tables, OUT, sys.argv[1:])
