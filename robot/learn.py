"""Stage B of acting on an alarm: does the humanoid learn from practised pushes when to correct, how, and when to leave itself alone? See report/notes.md.

Practice is pushes only: at each alarm state every correction's outcome is known, which only a simulator that can be rewound
allows. The outcome Ensemble learns each correction's chance of not falling from what the robot knows at the alarm. The rules
are then compared on the stage A alarm states (pushes, and a slippery floor and a weak joint that were never practised),
every rule on the same states.

Run from the repo root, after robot/branch.py: .venv/Scripts/python.exe -I robot/learn.py
Writes data/humanoid/branches/practice.npz (once) and results/learned.json, and prints it.
"""

import json
import time
from typing import Any

import numpy as np
from scipy.stats import binomtest

from robot.branch import CORRECTIONS, record, test_sets
from robot.paths import RESULTS
from robot.run import share
from robot.support.ensemble import Ensemble
from robot.support.score import bootstrap_ci

OUT = RESULTS / "learned.json"
PRACTICE_RUNS, PRACTICE_SEED, PUSH_M_S = 400, 5000, (1.0, 3.0)
MARGINS = np.arange(21) / 20
WORSE = 0.05                    # share of margin states where the learned choice may fall and carry on does not


def choices(value: np.ndarray, margin: float) -> np.ndarray:
    """Per state the correction used: the one of highest value other than carry on (column 0) if it beats carry on by more than the margin."""
    best = 1 + value[:, 1:].argmax(axis=1)
    return np.where(value[np.arange(len(value)), best] - value[:, 0] > margin, best, 0)


def outcome(fell: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """Select the fall outcome column chosen for each state."""
    return fell[np.arange(len(fell)), choice]


def margin_for(value: np.ndarray, fell: np.ndarray) -> float:
    """Return the smallest margin keeping states made worse than carry_on within `WORSE`."""
    return float(next(m for m in MARGINS if np.mean(outcome(fell, choices(value, m)) & ~fell[:, 0]) <= WORSE))


def hand_rule(tilt: np.ndarray, fell: np.ndarray) -> tuple[int, float]:
    """(correction, tilt threshold): the single correction with fewest falls, used above the threshold that leaves fewest falls, the largest on ties."""
    correction = 1 + int(fell[:, 1:].sum(axis=0).argmin())
    falls = {t: np.where(tilt > t, fell[:, correction], fell[:, 0]).sum() for t in np.sort(tilt)[::-1]}
    return correction, float(min(falls, key=lambda key: falls[key]))


def compare(ours: np.ndarray, theirs: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Falls under our rule against falls under theirs on the same states: the paired difference, its bootstrap interval, and the exact McNemar test."""
    prevented, caused = int(np.sum(theirs & ~ours)), int(np.sum(ours & ~theirs))
    return {
        "difference_in_fall_rate": float(np.mean(ours) - np.mean(theirs)),
        "ci95": list(bootstrap_ci(ours.astype(float) - theirs, rng)),
        "falls_prevented": prevented,
        "falls_caused": caused,
        "mcnemar_p": float(binomtest(caused, caused + prevented).pvalue) if caused + prevented else 1.0,
    }


if __name__ == "__main__":
    began, rng = time.perf_counter(), np.random.default_rng(0)
    practice = record("practice", "push", rng.uniform(*PUSH_M_S, PRACTICE_RUNS), PRACTICE_SEED)
    fell, fit = ~np.isnan(practice["fall_s"]), np.arange(len(practice["x"])) < len(practice["x"]) * 2 // 3
    learner = Ensemble(len(CORRECTIONS)).fit(
        np.repeat(practice["x"][fit], len(CORRECTIONS), axis=0),
        np.tile(np.arange(len(CORRECTIONS)), int(fit.sum())),
        ~fell[fit].ravel(),
    )
    margin = margin_for(learner.value(practice["x"][~fit]), fell[~fit])
    correction, above = hand_rule(practice["tilt"], fell)
    names = list(CORRECTIONS)
    out: dict[str, Any] = {
        "practice": {
            "runs": PRACTICE_RUNS,
            "alarm_states": len(fell),
            "fitting_states": int(fit.sum()),
            "margin_states": int((~fit).sum()),
            "falls": {name: share(fell[:, i]) for i, name in enumerate(names)},
            "margin": float(margin),
            "worse_than_carry_on_on_margin_states": share(outcome(fell[~fit], choices(learner.value(practice["x"][~fit]), margin)) & ~fell[~fit, 0]),
            "hand_rule": {"correction": names[correction], "tilt_rad_above": above},
        }
    }
    for mishap, cells in test_sets().items():
        x, tilt, fell = (np.concatenate([cell[k] for cell in cells.values()]) for k in ("x", "tilt", "fall_s"))
        fell = ~np.isnan(fell)
        choice = choices(learner.value(x), margin)
        rules: dict[str, np.ndarray] = (
            {"never": fell[:, 0]}
            | {f"always_{name}": fell[:, i] for i, name in enumerate(names) if i}
            | {"hand": np.where(tilt > above, fell[:, correction], fell[:, 0]), "learned": outcome(fell, choice), "oracle": fell.all(axis=1)}
        )
        fixed = min(list(rules)[:len(names)], key=lambda rule: int(rules[rule].sum()))
        alone = choice == 0
        out[mishap] = {
            "falls": {rule: share(f) for rule, f in rules.items()},
            "learned_against_never": compare(rules["learned"], rules["never"], rng),
            "best_fixed_rule": fixed,
            "learned_against_best_fixed": compare(rules["learned"], rules[fixed], rng),
            "learned_against_hand": compare(rules["learned"], rules["hand"], rng),
            "learned_chose": {name: int(np.sum(choice == i)) for i, name in enumerate(names)},
            "left_alone_and_no_correction_was_better": share(~(fell[alone, 0] & ~fell[alone].all(axis=1))),
            "worse_than_carry_on": share(rules["learned"] & ~fell[:, 0]),
        }
    out["wall_s"] = round(time.perf_counter() - began)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
