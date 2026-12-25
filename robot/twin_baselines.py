"""Does pushing the twin earn its cost? The twin of Stage TW2 against rankings made from the same fits with no push of a twin: how much is
wrong in total, and a linear model of danger. And is hidden damage hidden from the fits? Exploratory; computed from saved trials,
nothing simulated. See report/notes.md.

    python -m robot.twin_baselines
"""

from typing import Any

import numpy as np
from scipy.stats import binomtest

from robot import identify_sensed2 as sn2
from robot import twin as tw
from robot.checkpoint import read_trials, write_json
from robot.paths import RESULTS
from robot.stages.margin import kinds
from robot.stats import above
from robot.stethoscope import ridge

OUT = RESULTS / "twin-baselines.json"
PENALTY, FOLDS, REPEATS = 3.0, 10, 20
PENALTIES = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0)


def losses(fits: list[dict[str, Any]], torque: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each robot's positive strength losses and added frictions (as shares of the joint's quiet-walking torque); NaN without a fit."""
    lam, fri = (np.array([f[k] for f in fits], float) for k in ("lambda", "friction"))
    return np.maximum(lam, 0), np.maximum(fri, 0) / torque


def features(fits: list[dict[str, Any]], torque: np.ndarray) -> np.ndarray:
    """What the linear model reads: each kind of joint's loss and friction, left plus right, and the payload."""
    lam, fri = losses(fits, torque)
    n = lam.shape[1] // 2
    return np.c_[lam[:, :n] + lam[:, n:], fri[:, :n] + fri[:, n:], np.array([f["payload"] for f in fits], float)]


def linear(x: np.ndarray, y: np.ndarray, new: np.ndarray, spread: Any = None, penalty: float = PENALTY) -> np.ndarray:
    """Ridge on features divided by `spread`; by default their spread over the training robots."""
    mu, sd = x.mean(0), x.std(0) + 1e-9 if spread is None else spread
    return np.c_[(new - mu) / sd, np.ones(len(new))] @ ridge((x - mu) / sd, y, penalty)


def spreads(x: np.ndarray, everyone: np.ndarray) -> dict[str, Any]:
    """Ways to scale the features when the training robots `x` lack a kind of change. Its features are then only estimation noise, and
    dividing by their spread there blew a tested robot's up to 409 times. As they are, losses and frictions are already shares."""
    own = x.std(0) + 1e-9
    return {"as they are": np.ones(x.shape[1]), "as they are, payload in units of 0.3 kg": np.r_[np.ones(x.shape[1] - 1), 0.3], "training spread": own, "training spread, at least 0.1": np.maximum(own, 0.1),
            "everyone's spread": everyone, "training spread, noise left out": np.where(own < 0.1 * everyone, np.inf, own)}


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
    tried = {(name, p): np.full(len(x), np.nan) for name in spreads(x[ids], x[ids].std(0)) for p in PENALTIES}
    for i in ids:
        others = np.array([j for j in ids if not own[j] & own[i]])
        ways = spreads(x[others], x[fitted].std(0))
        for (name, p), prediction in tried.items():
            prediction[i] = linear(x[others], delta[others], x[i : i + 1], ways[name], p)[0]
    unseen, best = tried["as they are", PENALTY], max(tried, key=lambda k: tw.rho(tried[k][ids], delta[ids]))
    twins = held_out(x, pred, fitted)
    rankings = {"twin": pred, "total_severity": lam.sum(1) + fri.sum(1), "linear_on_pushed_robots": held_out(x, delta, ids),
                "linear_own_kind_left_out": unseen, "linear_own_kind_left_out_best": tried[best], "linear_on_twins": twins, "twin_and_linear_on_twins": (pred + twins) / 2}
    out: dict[str, Any] = {name: {"spearman": round(tw.rho(p[ids], delta[ids]), 4), "twin_minus": tw.compared(pred, p, s)} for name, p in rankings.items()}
    out["linear_own_kind_left_out_best"]["setting"] = list(best)
    out["linear_own_kind_left_out"]["by_setting"] = {name: [round(tw.rho(tried[name, p][ids], delta[ids]), 4) for p in PENALTIES] for name, _ in tried}
    faults = {i for i in ids if kind[i] in ("strength", "friction", "double")}
    boots = [b[np.isin(b, list(faults))] for b in s["boots"]]
    ranks = rankings | {f"lookup_{k}": np.array(v, float) for k, v in t["lookup"].items()}
    out["without_payload"] = {"n": len(faults), "spearman": {name: {"rho": round(tw.rho(p[sorted(faults)], delta[sorted(faults)]), 4),
                              "ci95": np.nanquantile([tw.rho(p[b], delta[b]) for b in boots], [0.025, 0.975]).round(4).tolist()} for name, p in ranks.items()}}
    flag = above(pred, tw.LINE)
    groups = {"dangerous_found": (flag, ids[dangerous[ids]]), "flagged_dangerous": (dangerous, ids[flag[ids]]), "healthy_flagged": (flag, np.flatnonzero(kind == "healthy")),
              "safe_changed_flagged": (flag, np.flatnonzero(s["safe"]))}
    out["rates"] = {name: {"k": int(hit[of].sum()), "n": len(of), "ci95": np.round(binomtest(int(hit[of].sum()), len(of)).proportion_ci(), 4).tolist()} for name, (hit, of) in groups.items()}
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
