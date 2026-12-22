"""Stage H of acting on an alarm: the G1's remaining push falls are mostly after sideways pushes. Does a changed response catch them? See report/notes.md.

The baseline is the lever stages D and G proved (walking command = half the felt velocity, joint torques x 1.5, for 1 s). Each
candidate is that lever with one change. Practice rewinds the simulator, as stage D did: at every alarm state carry on, the
dummy, the baseline and every candidate are tried. Two rules are then fixed on the practice states and measured on fresh pushes.

Record, one set per process:                    .venv/Scripts/python.exe -I robot/recovery/sideways.py practice_0      (and: practice_1, practice_2, test_1.5, test_2.0, test_2.5)
Then, for results/sideways.json:                .venv/Scripts/python.exe -I robot/recovery/sideways.py
"""

import sys
from typing import Any

import numpy as np

from robot.checkpoint import load_npz
from robot.core import lever, with_it
from robot.paths import DATA as DATA_ROOT
from robot.paths import RESULTS
from robot.recovery.branch import SETS as STAGE_A
from robot.recovery.decide import DATA as STAGE_D
from robot.recovery.decide import LEVERS as OLD
from robot.recovery.decide import NAMES, proven_lever, recorded
from robot.recovery.learn import outcome
from robot.recovery.noise import alarm_states, run_stage
from robot.recovery.run import stage2_alarm
from robot.stats import compare, quartiles
from robot.walker import CTRL_HZ, Walker

DATA, OUT = DATA_ROOT / "sideways", RESULTS / "sideways.json"
HALF, SIDE_FULL = with_it(0.5), with_it(np.array([0.5, 1.0]))      # the command: half the felt velocity; or its sideways part in full and its forward part at half
CANDIDATES = {
    "quick": lever(HALF, tempo=1.5, stiffness=1.5),
    "quicker": lever(HALF, tempo=2, stiffness=1.5),
    "held_2_s": lever(HALF, stiffness=1.5, hold_s=2),
    "eased": lever(HALF, stiffness=1.5, ease_s=0.5),
    "sideways_full": lever(SIDE_FULL, stiffness=1.5),
    "sideways_full_quick": lever(SIDE_FULL, tempo=1.5, stiffness=1.5),
    "sideways_full_quick_plain": lever(SIDE_FULL, tempo=1.5),
}
LEVERS = {"carry_on": OLD["carry_on"], "dummy_0": OLD["dummy_0"], "baseline": OLD["with_it_half_stiff"]} | CANDIDATES
RUNS, PRACTICE_SEED, TEST_SEED = 200, 80_000, 90_000        # runs per set; three practice sets and one test set per strength
SETS = (
    {f"practice_{n}": (np.random.default_rng([PRACTICE_SEED, 3]).uniform(1.0, 3.0, 3 * RUNS)[n * RUNS:(n + 1) * RUNS], PRACTICE_SEED + n * RUNS) for n in range(3)}
    | {f"test_{strength}": (np.full(RUNS, strength), TEST_SEED + n * RUNS) for n, strength in enumerate(STAGE_A["push"])}
)


def sideways(x: np.ndarray) -> np.ndarray:
    """[state]: did the felt velocity change more sideways than forward over the last gait cycle? Inputs 54 and 55 of stage D, which the robot has."""
    return np.abs(x[:, 55]) > np.abs(x[:, 54])


def diagnosis() -> dict[str, Any]:
    """Stage D's push test states with the alarm after the push: falls when never acting and under the proven lever, by where the push sent the robot."""
    sets = [load_npz(STAGE_D / f"test_push_{strength}.npz") for strength in STAGE_A["push"]]
    after = np.concatenate([s["alarm_row"] >= s["mishap_row"] for s in sets])
    x, fall_s = (np.concatenate([s[k] for s in sets])[after] for k in ("x", "fall_s"))
    fall_s = fall_s[:, [0, NAMES.index("with_it_half_stiff")]]
    angle = np.degrees(np.arctan2(x[:, 55], x[:, 54]))          # 0: sent forward, 90: to its left, 180: backward
    groups = {f"{a}_to_{a + 45}": (angle >= a) & (angle < a + 45) for a in range(-180, 180, 45)} | {"sideways": sideways(x), "fore_and_aft": ~sideways(x)}
    late = fall_s[:, 1] > LEVERS["baseline"][4] / CTRL_HZ
    return {
        name: {"states": int(m.sum()), "falls_never": int((~np.isnan(fall_s[m, 0])).sum()), "falls_proven_lever": int((~np.isnan(fall_s[m, 1])).sum())}
        for name, m in groups.items()
    } | {
        "falls_under_the_lever_after_its_hold": int(late.sum()),
        "of_them_caused_by_it": int((late & np.isnan(fall_s[:, 0])).sum()),
    }


def record(name: str) -> None:
    """Record one Stage H practice or test set."""
    walker, (expected, threshold) = Walker(), stage2_alarm()
    recorded(walker, DATA / f"{name}.npz", "push", *SETS[name], expected, threshold, LEVERS)


def rules(fell: np.ndarray, side: np.ndarray, rng: np.random.Generator) -> tuple[int, dict[bool, int]]:
    """From practice states, fell[state, lever] with the baseline first: (i) the one candidate (column) proven to beat the baseline, or 0, the baseline;
    (ii) the same within each class, {sideways or not: column}, the 5% shared among every class and candidate."""
    return proven_lever(fell, rng), {c: proven_lever(fell[side == c], rng, 2 * (fell.shape[1] - 1)) for c in (False, True)}


def loaded(kind: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """The recorded practice or test sets as one. Per lever whether each alarm state fell; then per alarm state its class, the seconds to
    its fall under each lever, the size of the felt velocity's change, and the push's strength; and what the alarm did."""
    sets = [load_npz(DATA / f"{name}.npz") for name in SETS if name.startswith(kind)]
    fell, counts = alarm_states(sets, LEVERS)
    x, fall_s, strength = (np.concatenate([s[k][s["alarm_row"] >= 0] for s in sets]) for k in ("x", "fall_s", "strength"))
    return fell, sideways(x), fall_s, np.linalg.norm(x[:, 54:56], axis=1), strength, counts


def classes(side: np.ndarray) -> dict[str, np.ndarray]:
    """Return boolean masks for all, sideways, and fore-and-aft alarm states."""
    return {"all": np.ones(len(side), dtype=bool), "sideways": side, "fore_and_aft": ~side}


def tables() -> dict[str, Any]:
    """Compute Stage H sideways-push analysis tables."""
    rng, names, base = np.random.default_rng(0), ["baseline", *CANDIDATES], list(LEVERS).index("baseline")
    fell, side, _, _, _, counts = loaded("practice")
    one, by_class = rules(np.stack([fell[name] for name in names], axis=1), side, rng)
    out: dict[str, Any] = {
        "diagnosis_stage_d": diagnosis(),
        "rule_one": names[one],
        "rule_by_class": {"sideways": names[by_class[True]], "fore_and_aft": names[by_class[False]]},
        "practice": counts | {label: {"states": int(m.sum()), "falls": {name: int(f[m].sum()) for name, f in fell.items()}} for label, m in classes(side).items()},
    }
    fell, side, fall_s, felt, strength, out["test"] = loaded("test")
    fell |= {"rule_one": fell[names[one]], "rule_by_class": outcome(np.stack([fell[name] for name in names], axis=1), np.where(side, by_class[True], by_class[False]))}
    for label, m in classes(side).items():
        left = fell["baseline"] & m
        out["test"][label] = {
            "states": int(m.sum()),
            "falls": {name: int(f[m].sum()) for name, f in fell.items()},
            "against_baseline": {name: compare(f[m], fell["baseline"][m], rng) for name, f in fell.items() if name not in ("carry_on", "dummy_0", "baseline")},
            "against_never": {name: compare(fell[name][m], fell["carry_on"][m], rng) for name in ("dummy_0", "baseline", "rule_one", "rule_by_class")},
            "falls_left_under_the_baseline": {
                "s_after_the_alarm": quartiles(fall_s[left, base]),
                "after_its_hold": int((fall_s[left, base] > LEVERS["baseline"][4] / CTRL_HZ).sum()),
                "felt_change_m_per_s": quartiles(felt[left]),
                "felt_change_where_it_stayed_up": quartiles(felt[m & ~fell["baseline"]]),
                "by_push_strength": {str(v): f"{int((left & (strength == v)).sum())} of {int((m & (strength == v)).sum())}" for v in STAGE_A["push"]},
                "under_every_candidate_too": int((left & np.all([fell[name] for name in CANDIDATES], axis=0)).sum()),
            },
        }
    return out


if __name__ == "__main__":
    run_stage(record, tables, OUT, sys.argv[1:2])
