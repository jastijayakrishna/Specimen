"""Phase 3: a test with a stated error rate for replacing the networks.

  python -m experiments.step3_learn.gate          # writes experiments/step3_learn/results/gate_check.json

learner.py replaces its networks whenever the new ones' mean log-loss on the protected memory is no higher.
`accepts` asks for evidence instead: the new replace the old only if a one-sided (1 - delta) upper bound on the
mean of (new loss - old loss) per protected decision is at most zero (high-confidence policy improvement,
Thomas et al. 2015). When one memory judges many updates the chances of a wrong acceptance add up, so delta is
split evenly over the number of tests planned, stated before practice starts. `negative_flips` counts the
decisions the old networks called right and the new call wrong (Yan et al. 2021).

The check: sequences of refits as the learner makes them, on synthetic decisions where a known share of the
batches teaches flipped outcomes or another rule. The truth of every refit comes from fresh decisions.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t

from experiments.step2_recover.fixes import FIXES
from experiments.step3_learn.learner import PROTECT_EVERY, REFIT_EVERY, Ensemble

CLIP = 1e-6                                   # as learner.log_loss
SPAN = 2 * np.log((1 - CLIP) / CLIP)          # the widest a difference of two clipped losses can be
DELTA, SEEDS, UPDATES, FRESH = 0.05, 5, 100, 20_000
KINDS = (70, 15, 15)                          # of the UPDATES batches: honest, outcomes flipped, decided by another input
SIZES, TRIALS = (20, 100, 500), 1000          # memories drawn afresh: their sizes, and how many per sequence


def losses(chance, ok):
    """Per-decision log-loss of the chance given to the fix that was tried."""
    chance = np.clip(chance, CLIP, 1 - CLIP)
    return -np.where(ok, np.log(chance), np.log(1 - chance))


def t_bound(d, delta):
    return d.mean() + t.ppf(1 - delta, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))


def bootstrap_bound(d, delta):
    return np.quantile(d[np.random.default_rng(0).integers(len(d), size=(2000, len(d)))].mean(axis=1), 1 - delta)


def bernstein_bound(d, delta):
    """Empirical Bernstein (Maurer & Pontil 2009): holds at every sample size for differences no wider than SPAN."""
    return d.mean() + np.sqrt(2 * d.var(ddof=1) * np.log(2 / delta) / len(d)) + 7 * SPAN * np.log(2 / delta) / (3 * (len(d) - 1))


def accepts(old, new, delta, planned=1, bound=t_bound):
    """Whether the new networks may replace the old: a one-sided (1 - delta / planned) bound says their mean loss is no higher.

    old, new: per-decision losses on the same protected decisions; planned: how many such tests this memory will judge."""
    return bool(bound(new - old, delta / planned) <= 0)


def negative_flips(old, new):
    """Decisions the old networks called right (the chance on the right side of 0.5) and the new call wrong."""
    return int(np.sum((old < np.log(2)) & (new >= np.log(2))))


BOUNDS = {"no higher": lambda d, delta: d.mean(), "t": t_bound, "bootstrap": bootstrap_bound, "Bernstein": bernstein_bound}
RULES = {name: lambda old, new, bound=bound: accepts(old, new, DELTA, bound=bound) for name, bound in BOUNDS.items()}
RULES["t, delta split"] = lambda old, new: accepts(old, new, DELTA, UPDATES)


def happens(x, fix, rng, sign_of=0):
    """As test_learner's two kinds under one name: the sign of one input decides whether "lift" or "home" works, here nine times in ten."""
    return rng.random(len(x)) < np.where(np.where(x[:, sign_of] > 0, fix == 1, fix == 2), 0.9, 0.1)


def decisions(n, rng):
    x, fix = rng.normal(size=(n, 4)), rng.integers(3, size=n)
    return x, fix, happens(x, fix, rng)


def stream(seed):
    """UPDATES batches of practice: inputs, fix tried, what truly happened, what was taught, and fresh decisions for the truth."""
    rng = np.random.default_rng(seed)
    x, fix, ok = decisions(UPDATES * REFIT_EVERY, rng)
    kind = np.repeat(rng.permutation(np.repeat(range(3), KINDS)), REFIT_EVERY)
    return x, fix, ok, np.where(kind == 1, ~ok, np.where(kind == 2, happens(x, fix, rng, 1), ok)), decisions(FRESH, rng)


def chance(net, x, fix):
    return net.chances(x).mean(axis=0)[np.arange(len(fix)), fix]


def protected(n):
    return np.arange(n) % PROTECT_EVERY == PROTECT_EVERY - 1


def refits(x, fix, ok):
    """The learner's refits in order: after every REFIT_EVERY decisions, new networks from all the unprotected ones so far."""
    for n in range(REFIT_EVERY, len(x) + 1, REFIT_EVERY):
        train = ~protected(n)
        yield Ensemble(len(FIXES)).fit(x[:n][train], fix[:n][train], ok[:n][train])


def sequence(seed):
    """Every refit's losses on each protected decision, judged by what truly happened and by what was taught, and on the fresh decisions."""
    x, fix, ok, taught, fresh = stream(seed)
    p = protected(len(x))
    honest, as_built, truth = [], [], []
    for net in refits(x, fix, taught):
        on_memory = chance(net, x[p], fix[p])
        honest.append(losses(on_memory, ok[p]))
        as_built.append(losses(on_memory, taught[p]))
        truth.append(losses(chance(net, *fresh[:2]), fresh[2]))
    return np.array(honest), np.array(as_built), np.array(truth)


def in_use(memory, rule):
    """The refit in use after each refit, when rule(old losses, new losses) judges on the protected memory so far. The first is taken as it comes."""
    used = [0]
    for u in range(1, len(memory)):
        seen = (u + 1) * REFIT_EVERY // PROTECT_EVERY
        used.append(u if rule(memory[used[-1], :seen], memory[u, :seen]) else used[-1])
    return np.array(used)


def share(k, n):
    """k of n, with the exact 95% interval."""
    return {"count": int(k), "of": int(n), "share": k / n if n else None, "ci95": list(binomtest(int(k), int(n)).proportion_ci()) if n else None}


def score(runs, rule):
    """One rule over sequences of (losses on the protected memory, losses on fresh decisions): what it accepted, against the truth."""
    took, worse, flips, loss, spoiled = [], [], [], [], 0
    for memory, truth in runs:
        used, true = in_use(memory, rule), truth.mean(axis=1)
        took.append(np.diff(used) > 0)
        worse.append(true[1:] > true[used[:-1]])
        flips += [negative_flips(truth[used[u]], truth[u + 1]) / truth.shape[1] for u in np.flatnonzero(took[-1])]
        loss.append(true[used].mean())
        spoiled += bool((took[-1] & worse[-1]).any())
    took, worse = np.concatenate(took), np.concatenate(worse)
    return {"updates_judged": took.size, "accepted": int(took.sum()),
            "accepted_that_are_truly_worse": share((took & worse).sum(), took.sum()),
            "truly_worse_that_were_accepted": share((took & worse).sum(), worse.sum()),
            "truly_better_that_were_rejected": share((~took & ~worse).sum(), (~worse).sum()),
            "negative_flips_per_accepted_update": float(np.mean(flips)) if flips else None,      # as a share of the fresh decisions
            "true_loss_of_the_networks_in_use": float(np.mean(loss)),
            "sequences_with_a_truly_worse_update_accepted": spoiled}


def afresh(truth, n, trials, rng):
    """Pairs of one sequence's refits, each pair judged on n decisions drawn afresh. Per bound: counts[truly worse, accepted]."""
    true, tally = truth.mean(axis=1), {name: np.zeros((2, 2), dtype=int) for name in BOUNDS}
    for _ in range(trials):
        old, new = rng.choice(len(truth), 2, replace=False)
        rows = rng.integers(truth.shape[1], size=n)
        for name, bound in BOUNDS.items():
            tally[name][int(true[new] > true[old]), int(accepts(truth[old, rows], truth[new, rows], DELTA, bound=bound))] += 1
    return tally


def saved(folder):
    """One learner's practice decisions in the order they were made: inputs, index of the fix tried, the lesson learned (as experiments/step3_learn/run.py)."""
    x, fix, ok = [], [], []
    for path in sorted((p for p in folder.glob("*.npz") if p.stem.isdigit()), key=lambda p: int(p.stem)):
        with np.load(path) as e:
            if e["alarm_row"] >= 0:
                x.append(e["x"])
                fix.append(list(FIXES).index(str(e["fix"])))
                ok.append(bool(e["ok"]) and not bool(e["hard_contact"]))
    return np.array(x), np.array(fix), np.array(ok)


def replay(folder):
    """One learner's saved practice through the rule in learner.py and through the t bound, each keeping its own networks."""
    x, fix, ok = saved(folder)
    p = protected(len(x))
    memory = np.array([losses(chance(net, x[p], fix[p]), ok[p]) for net in refits(x, fix, ok)])
    took = {name: np.diff(in_use(memory, RULES[name])) > 0 for name in ("no higher", "t", "t, delta split")}
    return {"decisions": len(x), "refits_judged": len(took["t"]), "accepted": {name: int(a.sum()) for name, a in took.items()},
            "disagreements_with_no_higher": {name: int((a != took["no higher"]).sum()) for name, a in took.items() if name != "no higher"}}


def main():
    runs, rng = [sequence(seed) for seed in range(SEEDS)], np.random.default_rng(0)
    out = {"delta": DELTA, "sequences": SEEDS, "updates_per_sequence": UPDATES, "batches_honest_flipped_shifted": KINDS, "memories_drawn_afresh": {}}
    for column, memory in enumerate(("protected_memory_honest", "protected_memory_spoiled_with_its_batch_as_the_learner_is_built")):
        out[memory] = {name: score([(run[column], run[2]) for run in runs], rule) for name, rule in RULES.items()}
    for n in SIZES:
        tally = [afresh(truth, n, TRIALS, rng) for *_, truth in runs]
        out["memories_drawn_afresh"][f"{n} protected decisions"] = {
            name: {"truly_worse_that_were_accepted": share(k[1, 1], k[1].sum()), "truly_better_that_were_rejected": share(k[0, 0], k[0].sum())}
            for name in BOUNDS for k in [sum(counts[name] for counts in tally)]}
    out["practice_replayed"] = {folder.as_posix(): replay(folder) for folder in sorted(Path("data/phase3").glob("*/learner*/practice"))}
    path = Path(__file__).with_name("results") / "gate_check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
