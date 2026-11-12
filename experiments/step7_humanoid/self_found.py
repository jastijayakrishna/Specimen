"""Stage I of acting on an alarm: the robot finds its own response. See NOTES.md.

Until now a person wrote the candidate levers and practice chose among them. Here the robot is given only the knobs. A response
is a point in a box: how much of the felt velocity becomes the walking command (forward, sideways), the gait clock's pace, the
joint-torque factor, how long all that is held and how long it eases back. A practice is 2,000 pushes with one try per alarm:
1,500 of search, then 500 that alternate the search's finalist with do nothing and alone decide whether it is adopted.
Each robot practises three times. Its three finalists are then measured on test pushes beside the hand-written levers.

Record, one practice per process:               .venv/Scripts/python.exe -I experiments/step7_humanoid/self_found.py g1 0       (and: g1 1, g1 2, h1 0, h1 1, h1 2)
then one test strength per process:             .venv/Scripts/python.exe -I experiments/step7_humanoid/self_found.py g1 test 1.5        (and: 2.0, 2.5; h1 test 1.0, 1.5, 2.0)
the same test watched 10 s after the alarm:      .venv/Scripts/python.exe -I experiments/step7_humanoid/self_found.py g1 test 1.5 10     (into watched_10_s/)
Then, for results/self_found.json:              .venv/Scripts/python.exe -I experiments/step7_humanoid/self_found.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
from scipy.stats import fisher_exact

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]        # -I leaves this folder and the repo root off the path
import h1
import levers as stage_c
import sideways
from decide import LEVERS as STAGE_D, alarm_state, recorded
from learn import compare
from levers import lever, with_it
from noise import alarm_states, paired
from practice import ROBOTS as STAGE_G, alarm_of, pick, saved, tally
from walker import CTRL_HZ, Walker

OUT = Path(__file__).with_name("results") / "self_found.json"
KNOBS = ("forward", "sideways", "clock", "torques", "hold_s", "ease_s")
BOX = np.array([(0, 1.5), (0, 1.5), (1, 2.5), (1, 2), (0.5, 3), (0, 1)]).T         # each knob's lowest and highest value
SEARCH, CONFIRM = 1500, 500                 # tries of a practice: the search, then the confirmation
RESPONSES, GENERATION, STEP = 16, 250, 0.1  # responses in play; tries between two changes of them; a changed copy's step, as a share of each knob's range
CONTROL, ENOUGH, PRACTICES = 5, 40, 3       # every fifth search try is do nothing; tries a finalist needs; practices per robot
# Per robot: where its data goes, its first practice seed (each practice takes the next 2,000), the hand-written choices tried
# beside its own on the test, and the test sets {push: (each run's strength, first seed)}. The G1's are stage H's test sets.
ROBOTS = {"g1": (Path("data/humanoid/self_found"), 110_000, {name: sideways.LEVERS[name] for name in ("carry_on", "dummy_0", "baseline", "quicker")},
                 {v: sideways.SETS[f"test_{v}"] for v in STAGE_G["g1"][4]}),
          "h1": (h1.DATA / "self_found", 120_000, {name: STAGE_D[name] for name in ("carry_on", "dummy_0", "with_it_quick")},
                 {v: (np.full(sideways.RUNS, v), 130_000 + n * sideways.RUNS) for n, v in enumerate(STAGE_G["h1"][4])})}


def response(knobs) -> tuple:
    """The lever of a point in the box. Do nothing has no knobs (nan): the lever that changes nothing."""
    if np.isnan(knobs[0]):
        return lever()
    forward, sideways, clock, torques, hold_s, ease_s = map(float, knobs)
    return lever(with_it(np.array([forward, sideways])), clock, torques, hold_s=hold_s, ease_s=round(ease_s * CTRL_HZ) / CTRL_HZ)


def population(rows, seed) -> tuple:
    """Every response a search has had after the tries `rows`, [response, knob] with do nothing as row 0, and which 16 are in play.

    It starts from 16 points drawn evenly from the box. After every 250 tries the half with the lower chance of no fall (posterior
    mean) goes, and each of the others adds a copy of itself with every knob moved by a random step, clipped to the box."""
    rng = np.random.default_rng([seed, 4])
    knobs, alive = np.vstack([np.full(len(KNOBS), np.nan), rng.uniform(*BOX, (RESPONSES, len(KNOBS)))]), np.arange(1, RESPONSES + 1)
    for n in range(GENERATION, min(len(rows), SEARCH - 1) + 1, GENERATION):
        tries, up = tally(rows[:n], len(knobs))
        keep = alive[np.argsort(-(1 + up[alive]) / (2 + tries[alive]), kind="stable")[:RESPONSES // 2]]
        alive = np.concatenate([keep, len(knobs) + np.arange(len(keep))])
        knobs = np.vstack([knobs, np.clip(knobs[keep] + STEP * (BOX[1] - BOX[0]) * rng.normal(size=(len(keep), len(KNOBS))), *BOX)])
    return knobs, alive


def finalist(tries, up) -> int:
    """The one response a search sends to confirmation: of those tried at least 40 times, the one whose chance of no fall has the
    highest 5th percentile (flat prior). 0, do nothing, when none was tried that often."""
    low = np.where(tries >= ENOUGH, betaincinv(1 + up, 1 + tries - up, 0.05), 0)
    low[0] = 0
    return int(np.argmax(low))


def practise(outcome, seed, pushes, rows, tries=SEARCH + CONFIRM):
    """A practice carried on from its tries so far, `rows`, up to try number `tries`: each new try's row, as stage G saved it.

    outcome(the try's seed, its push, its response's number and knobs): the alarm row, the push row and the seconds to the fall.
    Search: Thompson sampling over do nothing and the 16 responses in play, every fifth try given to do nothing. Confirmation: the
    finalist and do nothing in turn. A try's response depends only on the practice's seed and the tries before it."""
    strengths, start = np.random.default_rng([seed, 3]).uniform(*pushes, SEARCH + CONFIRM), len(rows)
    for i in range(start, tries):
        if i == start or i % GENERATION == 0:           # the responses in play change only here
            knobs, alive = population(rows, seed)
            arms = np.concatenate([[0], alive])
        counts = tally(rows[:SEARCH], len(knobs))
        if i < SEARCH:
            choice = int(arms[pick(i, *(c[arms] for c in counts), np.random.default_rng([seed + i, 2]), CONTROL)])
        else:
            choice = 0 if i % 2 else finalist(*counts)
        rows = np.vstack([rows, [seed + i, strengths[i], choice, *outcome(seed + i, strengths[i], choice, knobs[choice])]])
        yield rows[-1]


def practised(walker, path, seed, pushes, expected, threshold, tries=SEARCH + CONFIRM):
    """A practice on the simulator, each try appended to `path` as it ends. Started again, it carries on from the saved tries."""
    def outcome(seed, strength, choice, knobs):
        state = alarm_state(walker, seed, "push", strength, expected, threshold, {choice: response(knobs)})
        return state["alarm_row"], state["mishap_row"], state["fall_s"][0]
    for row in practise(outcome, seed, pushes, saved(path), tries):
        with path.open("a") as file:
            file.write(",".join(map(str, row)) + "\n")


def verdict(rows, seed) -> dict:
    """What a finished practice says: its finalist's knobs, the finalist's and do nothing's [no falls, tries] in the search and in the
    confirmation, and whether the finalist is adopted: fewer falls than do nothing in the confirmation, one-sided p < 0.05 (Fisher's exact test)."""
    knobs, _ = population(rows, seed)
    tallies = [tally(part, len(knobs)) for part in (rows[:SEARCH], rows[SEARCH:])]
    final = finalist(*tallies[0])
    search, confirmation = ({name: [int(up[j]), int(tries[j])] for name, j in (("finalist", final), ("do_nothing", 0))} for tries, up in tallies)
    p = float(fisher_exact([[tries - up, up] for up, tries in confirmation.values()], alternative="less")[1])
    return {"knobs": dict(zip(KNOBS, knobs[final].tolist())), "no_fall_of_tries_in_search": search, "no_fall_of_tries_in_confirmation": confirmation,
            "fisher_p": p, "adopted": p < 0.05}


def found(robot, practice) -> dict:
    """The verdict of one of the robot's recorded practices, and what the practice cost."""
    data, seed, _, _ = ROBOTS[robot]
    rows, seed = saved(data / f"practice_{practice}.csv"), seed + practice * (SEARCH + CONFIRM)
    assert len(rows) == SEARCH + CONFIRM
    return verdict(rows, seed) | {"first_seed": seed, "tries_with_no_alarm": int((rows[:, 3] < 0).sum()), "falls_in_practice": int((~np.isnan(rows[:, 5])).sum())}


def record(robot, part, strength=None, watch_s=None):
    data, seed, references, tests = ROBOTS[robot]
    if watch_s:                 # every response's outcome is read this many seconds after the alarm instead of levers.HORIZON's 5
        stage_c.HORIZON, data = int(watch_s) * CTRL_HZ, data / f"watched_{watch_s}_s"
    walker, (expected, threshold) = Walker(robot), alarm_of(robot)
    data.mkdir(parents=True, exist_ok=True)
    if part != "test":
        return practised(walker, data / f"practice_{part}.csv", seed + int(part) * (SEARCH + CONFIRM), STAGE_G[robot][2], expected, threshold)
    levers = references | {f"self_found_{n}": response(list(found(robot, n)["knobs"].values())) for n in range(PRACTICES)}
    strengths, seed = tests[float(strength)]
    if robot == "g1":           # stage D's recorder keeps x, what the robot knows at the alarm, to hold against stage H's
        recorded(walker, data / f"test_{strengths[0]}.npz", "push", strengths, seed, expected, threshold, levers)
    else:                       # stage F's does not: a run of the H1 with no alarm would have an x of another length
        h1.tested(walker, data / f"test_{strengths[0]}.npz", seed, strengths[0], expected, threshold, levers, len(strengths))


def tables() -> dict:
    rng, out = np.random.default_rng(0), {}
    for robot, (data, _, references, tests) in ROBOTS.items():
        own = {f"self_found_{n}": found(robot, n) for n in range(PRACTICES)}
        sets = h1.with_pooled({str(v): data / f"test_{v}.npz" for v in tests})
        for v, (new,) in list(sets.items())[:-1] if robot == "g1" else ():        # the same alarm states, and the same outcomes of the hand-written choices, as stage H recorded
            old = np.load(sideways.DATA / f"test_{v}.npz")
            assert all(np.array_equal(new[k], old[k]) for k in ("seed", "strength", "mishap_row", "alarm_row", "x"))
            assert np.array_equal(new["fall_s"][:, :len(references)], old["fall_s"][:, [list(sideways.LEVERS).index(name) for name in references]], equal_nan=True)
        out[robot] = {"practices": own}
        for name, recorded_sets in sets.items():
            fell, out[robot][name] = alarm_states(recorded_sets, references | own)
            out[robot][name] |= paired(fell, rng)
        best = min(list(references)[2:], key=out[robot]["pooled"]["falls"].get)         # the hand-written lever with fewest falls on these states, picked with hindsight
        for name, said in own.items():                  # fell is now that of the pooled states, the last of the sets
            said["test"] = {"against_do_nothing": out[robot]["pooled"]["against_carry_on"][name], f"against_{best}": compare(fell[name], fell[best], rng)}
        watched = [dict(np.load(data / "watched_10_s" / f"test_{v}.npz")) for v in tests]       # the same states, outcomes read 10 s after the alarm
        fell10, out[robot]["watched_10_s"] = alarm_states(watched, references | own)
        watch_rng = np.random.default_rng(1)        # its own generator, so the 5 s numbers above stay as they were
        out[robot]["watched_10_s"] |= paired(fell10, watch_rng) | {f"against_{best}": {name: compare(fell10[name], fell10[best], watch_rng) for name in own}}
        adopted = {name: said["test"]["against_do_nothing"] for name, said in own.items() if said["adopted"]}
        out[robot] |= {"adopted_and_more_falls_than_do_nothing_on_the_test": [name for name, c in adopted.items() if c["difference_in_fall_rate"] > 0],
                       "success": len(adopted) >= 2 and all(c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < 0.05 for c in adopted.values())}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        OUT.write_text(json.dumps(tables(), indent=1))
        print(OUT.read_text())
