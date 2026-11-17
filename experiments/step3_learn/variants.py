"""Phase 3: two changes to the table taken from how people learn from their errors, as variants to be judged.

  python -m experiments.step3_learn.variants      # writes experiments/step3_learn/results/variants_check.json

Fading (Smith, Ghazizadeh & Shadmehr 2006): counts that fade at every decision under the same failure name. With
two sets of counts, one fading fast and one slowly, the table sees their sum. Judged on true success rates that
switch A -> B -> A and on rates that never change, against the plain table and single rates of fading.

Weighted (Wei & Koerding 2009; Marko et al. 2012): a lesson counts for as much as the chance that the fix, and
not an outside disturbance, caused the outcome. In practice the robot knows one disturbance exactly, its own
sabotage: experiments/step2_recover/recover.py plays the fix in place of the spoiled actions, and what is left of the spoiled
stretch plays after the fix. The weight would be 1 - (spoiled steps still to come when the alarm fired) /
(spoiled steps in all), from `sabotage_start`, `sabotage_end` and `alarm_row` of the practice file (five rows
per control step), and 1 where `sabotage` is "none". Judged on synthetic practice where that share is drawn per
decision and decides the outcome in a share q of decisions. How the share is spread, and that such an outcome
is a failure whatever the fix, are assumptions: no practice run existed to measure them.
"""
import json
from pathlib import Path

import numpy as np

from catch.score import bootstrap_ci
from experiments.step3_learn.learner import Table

FIXES = ("carry on", "lift", "home")
A, B = (0.1, 0.3, 0.8), (0.1, 0.8, 0.3)       # true success rate of each fix: "home" is best under A, "lift" under B
PHASE, SEEDS = 300, 20                        # decisions between switches; practices per table
RATES, DECISIONS, PRACTICES = np.array((0.3, 0.5, 0.7)), 200, 500
OVERLAP = 0.6                                 # share of decisions whose alarm fired before the robot's own sabotage was over


class Fading(Table):
    """Counts fade at every decision under the same failure name: one set of counts per rate in `keep`, and the table sees their sum."""

    def __init__(self, fixes, keep):
        super().__init__(fixes)
        self.keep, self.sets = np.array(keep)[:, None, None], {}

    def learn(self, name, fix, ok):
        sets = self.sets.setdefault(name, np.zeros((len(self.keep), len(self.fixes), 2)))
        sets *= self.keep
        sets[:, self.fixes.index(fix), 0 if ok else 1] += 1
        self.counts[name] = sets.sum(axis=0)


class Weighted(Table):
    def learn(self, name, fix, ok, weight):
        """weight: the chance, 0 to 1, that the fix and not an outside disturbance caused the outcome."""
        self.counts.setdefault(name, np.zeros((len(self.fixes), 2)))[self.fixes.index(fix), 0 if ok else 1] += weight


TABLES = {"plain": lambda: Table(FIXES), "fading 0.9": lambda: Fading(FIXES, (0.9,)), "fading 0.99": lambda: Fading(FIXES, (0.99,)),
          "fading 0.999": lambda: Fading(FIXES, (0.999,)), "fast and slow": lambda: Fading(FIXES, (0.9, 0.999))}


def practice(table, rates, seed):
    """Practice by Thompson sampling while the true rates change every PHASE decisions.

    Per decision: whether the fix tried was the best one, and whether the duty choice after its lesson is."""
    rng, tried, duty = np.random.default_rng(seed), [], []
    for rate in np.repeat(rates, PHASE, axis=0):
        fix, best = table.explore("slip", rng), FIXES[np.argmax(rate)]
        table.learn("slip", fix, rng.random() < rate[FIXES.index(fix)])
        tried.append(fix == best)
        duty.append(table.best("slip") == best)
    return np.array(tried), np.array(duty)


def first_right(duty):
    """Decisions until the duty choice is right; one more than there were if it never is."""
    return int(np.argmax(np.append(duty, True))) + 1


def gap(a, b, rng):
    return {"difference": float(np.mean(a - b)), "ci95": bootstrap_ci(a - b, rng)}


def switches():
    rng, out = np.random.default_rng(0), {}
    for case, rates in (("rates_switch", (A, B, A)), ("rates_never_change", (A, A, A))):
        measured = {}
        for name, make in TABLES.items():
            runs = [practice(make(), rates, seed) for seed in range(SEEDS)]
            measured[name] = {"practice_mistakes": np.array([(~tried).sum() for tried, _ in runs]), "duty_mistakes": np.array([(~duty).sum() for _, duty in runs])}
            if rates[1] != rates[0]:
                measured[name] |= {f"decisions_until_duty_is_right_after_switch_{k}": np.array([first_right(duty[k * PHASE:(k + 1) * PHASE]) for _, duty in runs]) for k in (1, 2)}
        out[case] = {"mean": {name: {key: float(v.mean()) for key, v in m.items()} for name, m in measured.items()},
                     "fast_and_slow_minus": {name: {key: gap(measured["fast and slow"][key], v, rng) for key, v in m.items()} for name, m in measured.items() if name != "fast and slow"}}
    return out


def disturbances(q, n, rng):
    """Per decision: the share of the robot's own sabotage still to come when its alarm fired, and whether that decided the outcome (a share q does)."""
    left = rng.random(n) * (rng.random(n) < OVERLAP)
    return left, rng.random(n) < q * left / (OVERLAP / 2)


def blamed(q, weighted, seed):
    """One practice of DECISIONS: mean error of the success rates learned, share of tries on the best fix, whether the duty choice is the best fix."""
    rng = np.random.default_rng(seed)
    table, tried, best = Weighted(FIXES), [], FIXES[RATES.argmax()]
    for left, disturbed in zip(*disturbances(q, DECISIONS, rng)):
        fix = table.explore("slip", rng)
        table.learn("slip", fix, not disturbed and rng.random() < RATES[FIXES.index(fix)], 1 - left if weighted else 1.0)
        tried.append(fix == best)
    a, b = table.posterior("slip")
    return np.abs(a / (a + b) - RATES).mean(), np.mean(tried), table.best("slip") == best


def blame():
    rng, out = np.random.default_rng(0), {}
    for q in (0.0, 0.1, 0.3):
        plain, weighted = (np.array([blamed(q, w, seed) for seed in range(PRACTICES)], dtype=float).T for w in (False, True))
        out[f"q = {q}"] = {key: {"unweighted": float(u.mean()), "weighted": float(w.mean()), "weighted_minus_unweighted": gap(w, u, rng)}
                           for key, u, w in zip(("error_of_the_rates_learned", "share_of_tries_on_the_best_fix", "duty_choice_is_the_best_fix"), plain, weighted)}
    return out


def main():
    out = {"fast_and_slow": switches(), "weighted": blame()}
    path = Path(__file__).with_name("results") / "variants_check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
