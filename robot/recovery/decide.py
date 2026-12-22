"""Stage D of acting on an alarm: the pipeline with its found faults fixed, on fresh seeds. See report/notes.md.

Changed since stage B: the alarm is the velocity alarm (0.04 s after a push, not 0.22 s); the levers are those stage C found worth
keeping, and they read the velocity the legs feel, not the simulator's; practice covers all three mishaps; and a rule may act only
with proof, on practice states it was not fitted to, that it prevents more falls than it causes.

Record, any number of sets per process:      .venv/Scripts/python.exe -I robot/recovery/decide.py practice_push test_push_2.0
Then, for results/decided.json:     .venv/Scripts/python.exe -I robot/recovery/decide.py
"""

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import load_npz, save_npz_atomic
from robot.core import branch, lever, with_it
from robot.paths import DATA as DATA_ROOT
from robot.paths import RESULTS
from robot.recovery.alarm import first_alarm
from robot.recovery.branch import LOGGED, SETS, known
from robot.recovery.ensemble import Ensemble
from robot.recovery.learn import MARGINS, choices, outcome
from robot.recovery.levers import LEVERS as STAGE_C
from robot.recovery.run import BINS, scores, stage2_alarm
from robot.stats import compare, quartiles
from robot.walker import CTRL_HZ, SECONDS, Episode, Walker, fallen

DATA, OUT = DATA_ROOT / "decide", RESULTS / "decided.json"
# The levers tried at every alarm state, carry on first: the dummy, and what stage C found worth keeping, with two more doses of it.
LEVERS = {
    name: STAGE_C[name]
    for name in ("carry_on", "dummy_0", "stop", "with_it_half", "with_it_quick", "stiff", "with_it_stiff")
} | {"stiffer": lever(stiffness=2.0), "with_it_half_stiff": lever(with_it(0.5), stiffness=1.5)}
NAMES = tuple(LEVERS)
REAL = [i for i, name in enumerate(NAMES) if not name.startswith("dummy")]
INPUTS = 57                     # the G1: 51 of stage B, the felt velocity (3), its change over one gait cycle (2) and the velocity score


def feature_dim(actuated: int) -> int:
    """Length of `x` for a robot with this many actuated joints. The H1 has ten, so its vector is 51, not 57."""
    return 21 + 3 * int(actuated)


PRACTICE = {"push": (1.0, 3.0), "slip": (0.02, 0.1), "weak": (0.0, 0.15)}      # practice strengths are drawn between these, the slip's on a log scale
PRACTICE_RUNS, TEST_RUNS, FIRST_SEED = 400, 150, 10_000         # stages A to C used seeds below 6000


def sets() -> dict[str, tuple[str, np.ndarray, int]]:
    """{set name: (mishap, each run's strength, first seed)}: practice per mishap, and a test set for every strength of stage A."""
    out: dict[str, tuple[str, np.ndarray, int]] = {}
    seed = FIRST_SEED
    for mishap, (low, high) in PRACTICE.items():
        rng = np.random.default_rng(seed)
        strengths = np.exp(rng.uniform(np.log(low), np.log(high), PRACTICE_RUNS)) if mishap == "slip" else rng.uniform(low, high, PRACTICE_RUNS)
        out[f"practice_{mishap}"], seed = (mishap, strengths, seed), seed + PRACTICE_RUNS
    for mishap, strengths in SETS.items():
        for strength in strengths:
            out[f"test_{mishap}_{strength}"], seed = (mishap, np.full(TEST_RUNS, strength), seed), seed + TEST_RUNS
    return out


def realize(choice: Any, x: np.ndarray) -> tuple[Any, ...]:
    """A lever is a fixed response, or a function of what the robot knows at the alarm. Fixed responses are what every stage before this one used."""
    result = choice(x) if callable(choice) else choice
    assert isinstance(result, tuple)
    return result


def alarm_state(
    walker: Walker,
    seed: int,
    mishap: str | None,
    strength: float | None,
    expected: np.ndarray,
    threshold: dict[str, float],
    levers: Mapping[Any, Any] = LEVERS,
    horizon: int | None = None,
) -> dict[str, Any]:
    """A run up to its first velocity alarm, then every lever from the state there. Without an alarm: alarm_row -1, and whether the run fell.

    horizon: control steps the outcome is watched, the module's own 5 s when omitted."""
    run, rows, alarm = Episode(walker, seed, mishap, strength), [], None
    score: dict[str, np.ndarray] = {}
    while alarm is None and len(rows) < SECONDS * CTRL_HZ:
        rows.append(run.step())
        score = scores({k: np.array([[r[k] for r in rows]]) for k in LOGGED}, expected)
        alarm = first_alarm(score["velocity"][0], threshold["velocity"])
    out: dict[str, Any] = {
        "seed": seed,
        "strength": strength,
        "mishap_row": run.at,
        "alarm_row": -1 if alarm is None else alarm,
        "x": np.zeros(feature_dim(walker.model.nu)),
        "fall_s": np.full(len(levers), np.nan),
        "fell_unwarned": alarm is None and any(fallen(r["height"], r["tilt"], walker.fall_height) for r in rows),
    }
    if alarm is not None:
        now, before = rows[-1]["felt_v"], rows[-1 - BINS]["felt_v"]
        out["x"] = np.concatenate([
            known(rows[-1], walker.cmd, float(score["mismatch"][0, -1]), expected, walker.default),
            now,
            (now - before)[:2],
            [score["velocity"][0, -1]],
        ])
        if out["x"].shape != (feature_dim(walker.model.nu),):
            raise RuntimeError(f"alarm vector is {out['x'].size}, expected {feature_dim(walker.model.nu)}")
        out["fall_s"] = branch(run, [realize(choice, out["x"]) for choice in levers.values()], now, horizon)
    return out


def recorded(
    walker: Walker,
    path: Path,
    mishap: str | None,
    strengths: np.ndarray | list[float],
    seed: int,
    expected: np.ndarray,
    threshold: dict[str, float],
    levers: Mapping[str, Any] = LEVERS,
    horizon: int | None = None,
) -> None:
    """One run per strength, seeds counting up from `seed`, each to its alarm with every lever tried there: recorded once."""
    if not path.exists():
        states = [alarm_state(walker, seed + i, mishap, float(strength), expected, threshold, levers, horizon) for i, strength in enumerate(strengths)]
        save_npz_atomic(path, {k: np.array([s[k] for s in states]) for k in states[0]})
        print(path.name, len(states), flush=True)


def record(*names: str) -> None:
    """Record the named Stage D datasets."""
    walker, (expected, threshold), every = Walker(), stage2_alarm(), sets()
    for name in names:
        mishap, strengths, seed = every[name]
        recorded(walker, DATA / f"{name}.npz", mishap, strengths, seed, expected, threshold)


def proven(gain: np.ndarray, rng: np.random.Generator, candidates: int) -> float:
    """The mean gain per state (falls under carry on minus falls under a rule) that the states prove.

    The best of `candidates` rules is picked, so they share the 5% chance of calling luck a gain: this is the bootstrap's
    (5 / candidates)-th percentile. A state's gain is 1, 0 or -1, so a resample is three counts."""
    counts = rng.multinomial(len(gain), [np.mean(gain == 1), np.mean(gain == -1), np.mean(gain == 0)], size=100_000)
    return float(np.quantile(counts[:, 0] - counts[:, 1], 0.05 / candidates)) / len(gain)


def gate(value: np.ndarray, fell: np.ndarray, rng: np.random.Generator) -> float | None:
    """The margin by which a lever's value must beat carry on's before the learned rule acts: the one with the most proven gain on
    these states, which the networks were not fitted to. None when no margin's gain is proven; the rule then never acts."""
    gains = [proven(fell[:, 0].astype(int) - outcome(fell, choices(value, m)), rng, len(MARGINS)) for m in MARGINS]
    return float(MARGINS[int(np.argmax(gains))]) if max(gains) > 0 else None


def proven_lever(fell: np.ndarray, rng: np.random.Generator, candidates: int | None = None) -> int:
    """The one lever (column) with the most proven gain over carry on (column 0) if it were always used, or 0 when none is proven.

    candidates: how many share the 5%, when that is more than the levers given here."""
    gains = [proven(fell[:, 0].astype(int) - fell[:, j], rng, candidates or fell.shape[1] - 1) for j in range(1, fell.shape[1])]
    return 1 + int(np.argmax(gains)) if max(gains) > 0 else 0


def tables() -> dict[str, Any]:
    """Compute Stage D learned-vs-proven summary tables."""
    rng, every, out, learned, tested = np.random.default_rng(0), sets(), {}, {}, {}
    data = {name: load_npz(DATA / f"{name}.npz") for name in every}

    def states(kind: str, mishaps: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        d = [data[name] for name, (mishap, _, _) in every.items() if name.startswith(kind) and mishap in mishaps]
        merged = {k: np.concatenate([c[k] for c in d]) for k in d[0]}
        warned = merged["alarm_row"] >= 0
        late = (merged["alarm_row"] - merged["mishap_row"])[warned]
        return merged["x"][warned], ~np.isnan(merged["fall_s"][warned]), {
            "runs": len(warned),
            "alarm_states": int(warned.sum()),
            "falls_without_an_alarm": int(merged["fell_unwarned"].sum()),
            "alarm_before_the_mishap": int((late < 0).sum()),
            "alarm_s_after_the_mishap": quartiles((late[late >= 0] + 1) / CTRL_HZ),
        }

    for left_out in (None, *SETS):
        x, fell, _ = states("practice", [m for m in SETS if m != left_out])
        fell, order = fell[:, REAL], np.random.default_rng(1).permutation(len(x))
        fit, held = order[:len(x) * 2 // 3], order[len(x) * 2 // 3:]
        net = Ensemble(len(REAL)).fit(np.repeat(x[fit], len(REAL), axis=0), np.tile(np.arange(len(REAL)), len(fit)), ~fell[fit].ravel())
        learned[left_out] = net, gate(net.value(x[held]), fell[held], rng), proven_lever(fell, rng)
    for mishap in SETS:
        x, fell, counts = states("test", [mishap])
        real, names = fell[:, REAL], [NAMES[i] for i in REAL]
        rules: dict[str, np.ndarray] = (
            {"never": real[:, 0]}
            | {f"always_{name}": real[:, j] for j, name in enumerate(names) if j}
            | {"dummy": fell[:, NAMES.index("dummy_0")]}
        )
        out[mishap] = counts
        for label, key in (("practised", None), ("never_practised", mishap)):
            net, margin, choice_idx = learned[key]
            choice = np.zeros(len(x), dtype=int) if margin is None else choices(net.value(x), margin)
            rules |= {f"learned_{label}": outcome(real, choice), f"proven_lever_{label}": real[:, choice_idx]}
            out[mishap][label] = {
                "margin": margin,
                "proven_lever": names[choice_idx],
                "learned_chose": {name: int(np.sum(choice == j)) for j, name in enumerate(names)},
            }
        rules["best_lever_for_each_state_in_hindsight"] = np.asarray(real.all(axis=1))       # no rule can know it: near-falls flip under any change
        tested[mishap] = rules
    tested["all_three"] = {rule: np.concatenate([tested[mishap][rule] for mishap in SETS]) for rule in next(iter(tested.values()))}       # a robot is not told which mishap it meets
    for mishap, rules in tested.items():
        out.setdefault(mishap, {}).update(
            falls={rule: int(f.sum()) for rule, f in rules.items()},
            against_never={rule: compare(f, rules["never"], rng) for rule, f in rules.items() if rule != "never"},
            learned_against_proven_lever={label: compare(rules[f"learned_{label}"], rules[f"proven_lever_{label}"], rng) for label in ("practised", "never_practised")},
        )
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        OUT.write_text(json.dumps(tables(), indent=1), encoding="utf-8")
        print(OUT.read_text(encoding="utf-8"))
