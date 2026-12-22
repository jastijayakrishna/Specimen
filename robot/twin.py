"""Stage TW: each robot's own twin, built from what it identified of itself in quiet walking (Stage SN2's fits), is pushed in
simulation; does the twin's extra falling predict the robot's? As a bridge is load-rated from a model updated by its ambient vibration,
never by loading it to failure. Compared with the 32 s look-up. Stage TW2 reruns it with the corrections of 2026-12-21 (MuJoCo's mass
constants refreshed, no simulator force in the identification). Protocols in report/notes.md.

    python -m robot.twin --workers 18        (Stage TW2; Stage TW's results rebuild from its saved trials)
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot import identify_sensed2 as sn2
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.paths import RESULTS
from robot.stages import healthy_baseline as hb
from robot.stages import margin as mg
from robot.stages.fault_library import first_windows, nearest, scale
from robot.stats import above, at_least, flag_rule

OUT, TRIALS = RESULTS / "twin.json", RESULTS / "twin-trials.json.gz"
OUT2, TRIALS2 = RESULTS / "twin2.json", RESULTS / "twin2-trials.json.gz"
SPLITS, FULL_WALK = 500, 5000                     # random half splits for the label reliability; physics steps in a whole quiet walk
BASE = {"h1": 12_000_000, "g1": 12_300_000}       # robot pushes +10,000, twin pushes +20,000, quiet walks +100,000 + 100 per robot
CONFIG, TEST, LINE, BOOT = "quiet-real", 240, 0.05, 2000   # Stage SN2's fit used; its first 240 robots are tests, 240-245 calibration


def twin(fit: dict[str, Any]) -> dict[str, Any]:
    """The healthy model with the fit's strength losses, added frictions (N m) and payload (kg); none of them below zero loss."""
    faults = [{"joint": j, "kind": "strength", "level": round(max(1 - lam, 0.05), 5)} for j, lam in enumerate(fit["lambda"]) if lam > 0]
    faults += [{"joint": j, "kind": "friction", "friction_nm": round(c, 5)} for j, c in enumerate(fit["friction"]) if c > 0]
    return {"joint": None, "kind": "identified", "faults": faults, "benign": {"payload": max(fit["payload"], -2.0)}}


def record(task: tuple[str, int, dict[str, Any], dict[str, Any] | None, bool]) -> dict[str, Any]:
    """24 quiet walks; the robot's 160 pushes (if `push`); its twin's 160 pushes on other seeds (if it has a fit)."""
    robot, c, condition, double, push = task
    walks = [st.walk((robot, condition, BASE[robot] + 100_000 + 100 * c + i)) for i in range(st.WALKS)]
    falls = [st.pushed((robot, condition, BASE[robot] + 10_000 + i)) for i in range(st.PUSHES)] if push else None
    twin_falls = None if double is None else [st.pushed((robot, double, BASE[robot] + 20_000 + i)) for i in range(st.PUSHES)]
    return {"condition": c, "walks": walks, "falls": falls, "twin_falls": twin_falls}


def healthy(task: tuple[str, int, int]) -> int:
    """The healthy robot's push of `seed` on noise stream k (0: the push's own stream, as a robot's push uses)."""
    robot, seed, k = task
    return st.pushed((robot, {"kind": "healthy", "joint": None}, seed)) if k == 0 else hb.replayed((robot, seed, k))


def danger(falls: list[int], chance: np.ndarray, signs: np.ndarray) -> tuple[float, bool]:
    """Δ against the healthy fall chance per push; dangerous if Δ ≥ 0.10 with a two-sided sign-flip p < 0.05 (Stage HB's rule)."""
    d = np.array(falls) - chance
    p = (np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9) + 1) / (len(signs) + 1)
    return float(d.mean()), bool(at_least(d.mean(), st.DANGER) and p < 0.05)


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)  # type: ignore[attr-defined]


def measured(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]], chance: np.ndarray, twin_chance: np.ndarray) -> dict[str, Any]:
    """Everything the verdicts are read from, small enough to publish: kinds, each robot's and twin's falls, quiet-walk silence,
    the healthy fall chances, and the look-up's predictions (made from the stages' full walks)."""
    stages = mg.judged(robot)
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    z_lib, d_lib, k_lib, _ = mg.library(stages, mu, sd)
    z = first_windows(rows, 32, mu, sd)
    unseen = [np.array([not (k & mg.kinds(c)) for k in k_lib]) for c in conds]
    look = {"seen": nearest(z_lib, d_lib, z), "unseen": np.array([nearest(z_lib[m], d_lib[m], z[i : i + 1])[0] for i, m in enumerate(unseen)])}
    return {"kind": [c["kind"] for c in conds], "falls": [r["falls"] for r in rows], "twin_falls": [r["twin_falls"] for r in rows],
            "silent": [not any(w["fell"] for w in r["walks"]) for r in rows], "chance": chance.tolist(), "twin_chance": twin_chance.tolist(),
            "lookup": {k: [None if np.isnan(x) else float(x) for x in v] for k, v in look.items()}}


def truth(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Each robot's Δ and whether it is dangerous; a healthy robot not pushed takes the first healthy robot's pushes."""
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (hb.FLIPS, st.PUSHES))
    true = [danger(t["falls"][0] if f is None else f, np.array(t["chance"]), signs) for f in t["falls"]]
    return np.array([x[0] for x in true]), np.array([x[1] for x in true])


def predicted(falls: list[list[int] | None], chance: list[float], no_fit: float = np.nan) -> np.ndarray:
    """A twin's Δ against the healthy fall chance on its pushes; `no_fit` for a robot with no twin (Stage TW: NaN, unscored; from
    Stage TW2 on: 1.0, flagged, since a failed identification is no evidence of safety)."""
    return np.array([no_fit if f is None else float(np.mean(np.array(f) - np.array(chance))) for f in falls])


def sample(t: dict[str, Any]) -> dict[str, Any]:
    """The scored robots (silent, changed, with a Stage TW twin), their labels and Stage TW's bootstrap draws over them."""
    kind, silent = np.array(t["kind"]), np.array(t["silent"])
    delta, dangerous = truth(t)
    test = silent & (kind != "healthy") & ~np.isnan(predicted(t["twin_falls"], t["twin_chance"], t.get("no_fit", np.nan)))
    ids = np.flatnonzero(test)
    rng = np.random.default_rng(0)
    return {"kind": kind, "silent": silent, "delta": delta, "dangerous": dangerous, "test": test, "ids": ids,
            "safe": test & np.isin(kind, ["payload", "floor", "slope"]) & ~dangerous, "boots": [rng.choice(ids, len(ids)) for _ in range(BOOT)]}


def rates(p: np.ndarray, s: dict[str, Any]) -> dict[str, Any]:
    """Spearman with Δ over the scored robots; shares flagged (predicted Δ above LINE) among the dangerous, healthy and safe changed; by kind."""
    kind, delta, dangerous, test = s["kind"], s["delta"], s["dangerous"], s["test"]

    def share(m: np.ndarray, line: float = LINE) -> float | None:
        return round(float(np.mean(above(p[m], line))), 4) if m.any() else None

    def confusion(line: float) -> dict[str, Any]:
        """Over every scored robot: dangerous ones flagged or missed, the rest (changed but below the danger rule) flagged or not."""
        flag = above(p, line)
        n = {"dangerous_flagged": int((test & dangerous & flag).sum()), "dangerous_missed": int((test & dangerous & ~flag).sum()),
             "other_flagged": int((test & ~dangerous & flag).sum()), "other_cleared": int((test & ~dangerous & ~flag).sum())}
        flagged = n["dangerous_flagged"] + n["other_flagged"]
        return n | {"precision": round(n["dangerous_flagged"] / flagged, 4) if flagged else None, "found": share(test & dangerous, line)}
    return {"spearman": round(rho(p[s["ids"]], delta[s["ids"]]), 4), "dangerous_found": share(test & dangerous), "healthy_flagged": share(kind == "healthy"),
            "safe_changed_flagged": share(s["safe"]), "confusion": confusion(LINE),
            "by_line": {str(line): confusion(line) for line in (0.0, 0.025, 0.05, 0.075, 0.10)},
            "by_kind": {k: {"n": int((test & (kind == k)).sum()), "dangerous": int((test & (kind == k) & dangerous).sum()),
                            "spearman": round(rho(p[test & (kind == k)], delta[test & (kind == k)]), 4) if (test & (kind == k)).sum() > 2 else None,
                            "found": share(test & (kind == k) & dangerous)} for k in dict.fromkeys(kind[s["ids"]])}}


def compared(p: np.ndarray, q: np.ndarray, s: dict[str, Any]) -> dict[str, Any]:
    """p's Spearman with Δ less q's, with a paired bootstrap interval over the scored robots."""
    delta, ids = s["delta"], s["ids"]
    diff = [rho(p[b], delta[b]) - rho(q[b], delta[b]) for b in s["boots"]]
    return {"rho": round(rho(p[ids], delta[ids]) - rho(q[ids], delta[ids]), 4), "ci95": np.round(np.nanquantile(diff, [0.025, 0.975]), 4).tolist()}


def decided(falls: list[list[int] | None], chance: list[float], s: dict[str, Any], no_fit: float = np.nan) -> dict[str, dict[str, int]]:
    """Each scored twin's decision with its own push noise counted: flagged if its Δ's 95% interval lies above LINE, cleared if below,
    else inconclusive (more twin pushes would settle it). A robot with no twin is flagged."""
    out: dict[str, dict[str, int]] = {k: {"flagged": 0, "cleared": 0, "inconclusive": 0} for k in ("dangerous", "other")}
    for i in s["ids"]:
        if falls[i] is None:
            verdict = "flagged" if no_fit >= LINE else "cleared"
        else:
            d = np.array(falls[i]) - np.array(chance)
            half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
            verdict = "flagged" if above(d.mean() - half, LINE) else "cleared" if above(LINE, d.mean() + half) else "inconclusive"
        out["dangerous" if s["dangerous"][i] else "other"][verdict] += 1
    return out


def reliability(t: dict[str, Any], ids: np.ndarray) -> dict[str, Any]:
    """The labels' own reliability: Spearman between the Δ read from two random halves of each robot's pushes, stepped up to all of
    them (Spearman-Brown), over SPLITS random balanced splits. An estimate of how well any ranking could agree with these labels."""
    falls = np.array([t["falls"][0] if f is None else f for f in t["falls"]], float)
    chance, rng, out = np.array(t["chance"]), np.random.default_rng(1), []
    for _ in range(SPLITS):
        half = np.zeros(st.PUSHES, bool)
        half[rng.choice(st.PUSHES, st.PUSHES // 2, replace=False)] = True
        r = rho((falls[:, half] - chance[half]).mean(1)[ids], (falls[:, ~half] - chance[~half]).mean(1)[ids])
        out.append(2 * r / (1 + r))
    return {"median": round(float(np.median(out)), 4), "range95": np.quantile(out, [0.025, 0.975]).round(4).tolist()}


def met(r: dict[str, Any]) -> bool:
    """At least 80% of dangerous robots flagged, at most 10% of healthy and of safe changed ones."""
    return flag_rule(r["dangerous_found"], r["healthy_flagged"], r["safe_changed_flagged"])


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (hb.FLIPS, st.PUSHES))
    s, chance = sample(t), np.array(t["chance"])
    kind, delta, dangerous, test, ids = s["kind"], s["delta"], s["dangerous"], s["test"], s["ids"]
    no_fit = t.get("no_fit", np.nan)
    pred = predicted(t["twin_falls"], t["twin_chance"], no_fit)
    look = {k: np.array(v, float) for k, v in t["lookup"].items()}
    half = [danger(f[k::2], chance[k::2], signs[:, : len(chance[k::2])])[0] if f else 0.0 for k in (0, 1) for f in t["falls"]]
    ceiling = rho(np.array(half[: len(kind)])[ids], np.array(half[len(kind) :])[ids])
    out: dict[str, Any] = {"n": int(test.sum()), "dangerous": int((test & dangerous).sum()), "silent": int(s["silent"].sum()), "no_fit": sum(f is None for f in t["twin_falls"]),
                           "label_split_half_spearman": round(ceiling, 4), "label_ceiling": round(2 * ceiling / (1 + ceiling), 4),
                           "label_reliability": reliability(t, ids), "decisions": decided(t["twin_falls"], t["twin_chance"], s, no_fit),
                           "conditions": [{"kind": str(k), "delta": round(float(d), 4), "dangerous": bool(x), "silent": bool(q),
                                           "twin": None if np.isnan(p) else round(float(p), 4)} for k, d, x, q, p in zip(kind, delta, dangerous, s["silent"], pred, strict=True)],
                           "twin": rates(pred, s), "lookup": {k: rates(v, s) for k, v in look.items()}}
    combos = test & np.isin(kind, ["double", "payload_fault"])
    for name, p in look.items():
        out[f"twin_minus_{name}"] = compared(pred, p, s)
    out["verdicts"] = {"tw1": out["twin_minus_unseen"]["ci95"][0] > 0, "tw2": out["twin_minus_seen"]["ci95"][0] > -0.10, "tw3": met(out["twin"]),
                       "tw4": rho(pred[combos], delta[combos]) >= 0.5}
    out["combinations_spearman"] = round(rho(pred[combos], delta[combos]), 4)
    if "walked" in t:                                   # Stage TW2 on: robots whose 4 identification walks all ran to the end
        whole = np.array([w is not None and all(x >= FULL_WALK for x in w) for w in t["walked"]])
        out["whole_walks"] = {"truncated": int((test & ~whole).sum()), "spearman": round(rho(pred[test & whole], delta[test & whole]), 4),
                              "twin": rates(np.where(test & whole, pred, np.nan), s | {"test": test & whole, "ids": np.flatnonzero(test & whole),
                                                                                      "safe": s["safe"] & whole})}
    return out


def run(workers: int) -> None:
    """Stage TW2: Stage TW on the same robots and seeds with the corrected code: the fits identified afresh (exact model, nothing but
    what a robot senses), every robot's walks and pushes and its twin's pushes simulated again with the mass constants refreshed."""
    from robot import twin_mismatch as tm  # its identification runs here too; it builds on this module

    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        raw = tm.fits(robot, "exact", workers)
        fits = sn2.corrected(raw, raw[TEST:])[:TEST]
        conds = read_json(st.ROOT / f"identify-sensed2-{robot}.json")["plan"]["conditions"][:TEST]
        twins = [None if f["payload"] is None else twin(f) for f in fits]
        plan = {"robot": robot, "base": BASE[robot], "config": CONFIG, "conditions": conds, "twins": twins}
        tasks = [(robot, c, cond, twins[c], c == 0 or cond["kind"] != "healthy") for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"twin2-{robot}.json", plan).collect_in("rows", tasks, record, workers)
        seeds = [BASE[robot] + off + i for off in (10_000, 20_000) for i in range(st.PUSHES)]
        reps = Checkpoint(st.ROOT / f"twin2-healthy-{robot}.json", {"robot": robot, "replays": hb.REPLAYS}).collect_in(
            "rows", [(robot, s, k) for s in seeds for k in range(hb.REPLAYS + 1)], healthy, workers)
        chance = np.array(reps).reshape(2, st.PUSHES, hb.REPLAYS + 1).mean(2)
        trials[robot] = measured(robot, conds, rows, chance[0], chance[1]) | {"no_fit": 1.0, "walked": [f["walked"] for f in fits], "fits": fits}
        result[robot] = analysed(trials[robot])
        write_json(OUT2, result)
        write_trials(TRIALS2, trials)
        print(robot, {k: result[robot][k] for k in ("n", "dangerous", "label_ceiling", "verdicts")}, flush=True)
    write_json(OUT2, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in result) for v in ("tw1", "tw2", "tw3", "tw4")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    run(parser.parse_args().workers)
