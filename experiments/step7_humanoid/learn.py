"""Stage B of acting on an alarm: does the humanoid learn from practised pushes when to correct, how, and when to leave itself alone? See experiments/step7_humanoid/NOTES.md.

Practice is pushes only: at each alarm state every correction's outcome is known, which only a simulator that can be rewound
allows. step3_learn's Ensemble learns each correction's chance of not falling from what the robot knows at the alarm. The rules
are then compared on the stage A alarm states (pushes, and a slippery floor and a weak joint that were never practised),
every rule on the same states.

Run from the repo root, after experiments/step7_humanoid/branch.py: .venv/Scripts/python.exe -I experiments/step7_humanoid/learn.py
Writes data/humanoid/branches/practice.npz (once) and experiments/step7_humanoid/results/learned.json, and prints it.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]        # -I leaves this folder and the repo root off the path
from branch import CORRECTIONS, record, test_sets
from catch.score import bootstrap_ci
from experiments.step3_learn.learner import Ensemble
from run import share

OUT = Path("experiments/step7_humanoid/results/learned.json")
PRACTICE_RUNS, PRACTICE_SEED, PUSH_M_S = 400, 5000, (1.0, 3.0)
MARGINS = np.arange(21) / 20
WORSE = 0.05                    # share of margin states where the learned choice may fall and carry on does not


def choices(value, margin):
    """Per state the correction used: the one of highest value other than carry on (column 0) if it beats carry on by more than the margin."""
    best = 1 + value[:, 1:].argmax(axis=1)
    return np.where(value[np.arange(len(value)), best] - value[:, 0] > margin, best, 0)


def outcome(fell, choice):
    return fell[np.arange(len(fell)), choice]


def margin_for(value, fell) -> float:
    return next(m for m in MARGINS if np.mean(outcome(fell, choices(value, m)) & ~fell[:, 0]) <= WORSE)


def hand_rule(tilt, fell) -> tuple:
    """(correction, tilt threshold): the single correction with fewest falls, used above the threshold that leaves fewest falls, the largest on ties."""
    correction = 1 + int(fell[:, 1:].sum(axis=0).argmin())
    falls = {t: np.where(tilt > t, fell[:, correction], fell[:, 0]).sum() for t in np.sort(tilt)[::-1]}
    return correction, float(min(falls, key=falls.get))


def compare(ours, theirs, rng) -> dict:
    """Falls under our rule against falls under theirs on the same states: the paired difference, its bootstrap interval, and the exact McNemar test."""
    prevented, caused = int(np.sum(theirs & ~ours)), int(np.sum(ours & ~theirs))
    return {"difference_in_fall_rate": float(np.mean(ours) - np.mean(theirs)), "ci95": bootstrap_ci(ours.astype(float) - theirs, rng),
            "falls_prevented": prevented, "falls_caused": caused, "mcnemar_p": float(binomtest(caused, caused + prevented).pvalue) if caused + prevented else 1.0}


if __name__ == "__main__":
    began, rng = time.perf_counter(), np.random.default_rng(0)
    practice = record("practice", "push", rng.uniform(*PUSH_M_S, PRACTICE_RUNS), PRACTICE_SEED)
    fell, fit = ~np.isnan(practice["fall_s"]), np.arange(len(practice["x"])) < len(practice["x"]) * 2 // 3
    learner = Ensemble(len(CORRECTIONS)).fit(np.repeat(practice["x"][fit], len(CORRECTIONS), axis=0), np.tile(np.arange(len(CORRECTIONS)), fit.sum()), ~fell[fit].ravel())
    margin = margin_for(learner.value(practice["x"][~fit]), fell[~fit])
    correction, above = hand_rule(practice["tilt"], fell)
    names = list(CORRECTIONS)
    out = {"practice": {"runs": PRACTICE_RUNS, "alarm_states": len(fell), "fitting_states": int(fit.sum()), "margin_states": int((~fit).sum()),
                        "falls": {name: share(fell[:, i]) for i, name in enumerate(names)}, "margin": float(margin),
                        "worse_than_carry_on_on_margin_states": share(outcome(fell[~fit], choices(learner.value(practice["x"][~fit]), margin)) & ~fell[~fit, 0]),
                        "hand_rule": {"correction": names[correction], "tilt_rad_above": above}}}
    for mishap, cells in test_sets().items():
        x, tilt, fell = (np.concatenate([cell[k] for cell in cells.values()]) for k in ("x", "tilt", "fall_s"))
        fell = ~np.isnan(fell)
        choice = choices(learner.value(x), margin)
        rules = {"never": fell[:, 0]} | {f"always_{name}": fell[:, i] for i, name in enumerate(names) if i} | {
            "hand": np.where(tilt > above, fell[:, correction], fell[:, 0]), "learned": outcome(fell, choice), "oracle": fell.all(axis=1)}
        fixed = min(list(rules)[:len(names)], key=lambda rule: rules[rule].sum())
        alone = choice == 0
        out[mishap] = {"falls": {rule: share(f) for rule, f in rules.items()},
                       "learned_against_never": compare(rules["learned"], rules["never"], rng),
                       "best_fixed_rule": fixed, "learned_against_best_fixed": compare(rules["learned"], rules[fixed], rng),
                       "learned_against_hand": compare(rules["learned"], rules["hand"], rng),
                       "learned_chose": {name: int(np.sum(choice == i)) for i, name in enumerate(names)},
                       "left_alone_and_no_correction_was_better": share(~(fell[alone, 0] & ~fell[alone].all(axis=1))),
                       "worse_than_carry_on": share(rules["learned"] & ~fell[:, 0])}
    out["wall_s"] = round(time.perf_counter() - began)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
