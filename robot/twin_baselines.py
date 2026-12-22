"""Does pushing the twin earn its cost? The twin of Stage TW2 against rankings made from the same fits with no push of a twin: how much is
wrong in total, and a linear model of danger. And is hidden damage hidden from the fits? Exploratory; computed from saved trials,
nothing simulated. See report/notes.md.

    python -m robot.twin_baselines
"""

from typing import Any

import numpy as np

from robot import identify_sensed2 as sn2
from robot import twin as tw
from robot.checkpoint import read_trials, write_json
from robot.paths import RESULTS
from robot.stages.margin import kinds
from robot.stats import above
from robot.stethoscope import ridge

OUT = RESULTS / "twin-baselines.json"
PENALTY, FOLDS, REPEATS = 3.0, 10, 20


def losses(fits: list[dict[str, Any]], torque: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each robot's positive strength losses and added frictions (as shares of the joint's quiet-walking torque); NaN without a fit."""
    lam, fri = (np.array([f[k] for f in fits], float) for k in ("lambda", "friction"))
    return np.maximum(lam, 0), np.maximum(fri, 0) / torque


def features(fits: list[dict[str, Any]], torque: np.ndarray) -> np.ndarray:
    """What the linear model reads: each kind of joint's loss and friction, left plus right, and the payload."""
    lam, fri = losses(fits, torque)
    n = lam.shape[1] // 2
    return np.c_[lam[:, :n] + lam[:, n:], fri[:, :n] + fri[:, n:], np.array([f["payload"] for f in fits], float)]


def linear(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> np.ndarray:
    mu, sd = x.mean(0), x.std(0) + 1e-9
    return np.c_[(new - mu) / sd, np.ones(len(new))] @ ridge((x - mu) / sd, y, PENALTY)


def held_out(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Every robot of `ids` predicted by linear models that never saw it, averaged over REPEATS random splits into FOLDS."""
    out = np.full(len(x), np.nan)
    out[ids] = 0
    for r in range(REPEATS):
        fold = np.random.default_rng(r).permutation(len(ids)) % FOLDS
        for k in range(FOLDS):
            out[ids[fold == k]] += linear(x[ids[fold != k]], y[ids[fold != k]], x[ids[fold == k]]) / REPEATS
    return out


def analysed(t: dict[str, Any], conds: list[dict[str, Any]], torque: np.ndarray) -> dict[str, Any]:
    s = tw.sample(t)
    ids, delta, kind, dangerous = s["ids"], s["delta"], s["kind"], s["dangerous"]
    pred, x, (lam, fri) = tw.predicted(t["twin_falls"], t["twin_chance"], 1.0), features(t["fits"], torque), losses(t["fits"], torque)
    fitted, own = np.flatnonzero(~np.isnan(x[:, 0])), [kinds(c) for c in conds]
    unseen = np.full(len(x), np.nan)
    for i in ids:
        others = np.array([j for j in ids if not own[j] & own[i]])
        unseen[i] = linear(x[others], delta[others], x[i : i + 1])[0]
    twins = held_out(x, pred, fitted)
    rankings = {"twin": pred, "total_severity": lam.sum(1) + fri.sum(1), "linear_on_pushed_robots": held_out(x, delta, ids),
                "linear_own_kind_left_out": unseen, "linear_on_twins": twins, "twin_and_linear_on_twins": (pred + twins) / 2}
    out: dict[str, Any] = {name: {"spearman": round(tw.rho(p[ids], delta[ids]), 4), "twin_minus": tw.compared(pred, p, s)} for name, p in rankings.items()}
    missed = ids[dangerous[ids] & ~above(pred[ids], tw.LINE)]
    line = rankings["linear_on_pushed_robots"]
    out["linear_on_pushed_robots"] |= {k: tw.rates(line, s)["confusion"][k] for k in ("dangerous_flagged", "dangerous_missed", "other_flagged")} | {
        "twin_missed": len(missed), "of_them_flagged": int(above(line[missed], tw.LINE).sum())}
    largest = np.fmax(lam, fri).max(1)
    out["seen_in_quiet_walking"] = {"healthy_largest_change": round(float(largest[kind == "healthy"].max()), 4), "dangerous": int(dangerous[ids].sum()),
                                    "dangerous_above_it": int((largest[ids][dangerous[ids]] > largest[kind == "healthy"].max()).sum())}
    return out


def main() -> None:
    trials, fits = read_trials(tw.TRIALS2), read_trials(sn2.TRIALS)
    write_json(OUT, {r: analysed(trials[r], fits[r]["conditions"][: tw.TEST], np.array(fits[r]["torque"])) for r in ("h1", "g1")})


if __name__ == "__main__":
    main()
