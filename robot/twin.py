"""Stage TW: each robot's own twin, built from what it identified of itself in quiet walking (Stage SN2's fits), is pushed in
simulation; does the twin's extra falling predict the robot's? As a bridge is load-rated from a model updated by its ambient vibration,
never by loading it to failure. Compared with the 32 s look-up. Protocol in report/notes.md.

    python -m robot.twin --workers 18
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot import healthy_baseline as hb
from robot import identify_sensed2 as sn2
from robot import margin as mg
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.fault_library import first_windows, nearest, scale
from robot.paths import RESULTS

OUT = RESULTS / "twin.json"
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
    return float(d.mean()), bool(d.mean() >= st.DANGER and p < 0.05)


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)  # type: ignore[attr-defined]


def analysed(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]], chance: np.ndarray, twin_chance: np.ndarray) -> dict[str, Any]:
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (hb.FLIPS, st.PUSHES))
    kind = np.array([c["kind"] for c in conds])
    true = [danger(rows[0]["falls"] if r["falls"] is None else r["falls"], chance, signs) for r in rows]
    delta, dangerous = np.array([t[0] for t in true]), np.array([t[1] for t in true])
    pred = np.array([np.nan if r["twin_falls"] is None else float(np.mean(np.array(r["twin_falls"]) - twin_chance)) for r in rows])
    silent = np.array([not any(w["fell"] for w in r["walks"]) for r in rows])

    stages = mg.judged(robot)
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    z_lib, d_lib, k_lib, _ = mg.library(stages, mu, sd)
    z = first_windows(rows, 32, mu, sd)
    unseen = [np.array([not (k & mg.kinds(c)) for k in k_lib]) for c in conds]
    look = {"seen": nearest(z_lib, d_lib, z), "unseen": np.array([nearest(z_lib[m], d_lib[m], z[i : i + 1])[0] for i, m in enumerate(unseen)])}

    test = silent & (kind != "healthy") & ~np.isnan(pred)
    ids = np.flatnonzero(test)
    safe = test & np.isin(kind, ["payload", "floor", "slope"]) & ~dangerous
    half = [danger(r["falls"][k::2], chance[k::2], signs[:, : len(chance[k::2])])[0] if r["falls"] else 0.0 for k in (0, 1) for r in rows]
    ceiling = rho(np.array(half[: len(rows)])[ids], np.array(half[len(rows) :])[ids])

    def rates(p: np.ndarray) -> dict[str, Any]:
        def share(m: np.ndarray) -> float | None:
            return round(float(np.mean(p[m] > LINE)), 4) if m.any() else None
        return {"spearman": round(rho(p[ids], delta[ids]), 4), "dangerous_found": share(test & dangerous), "healthy_flagged": share(kind == "healthy"),
                "safe_changed_flagged": share(safe),
                "by_kind": {k: {"n": int((test & (kind == k)).sum()), "dangerous": int((test & (kind == k) & dangerous).sum()),
                                "spearman": round(rho(p[test & (kind == k)], delta[test & (kind == k)]), 4) if (test & (kind == k)).sum() > 2 else None,
                                "found": share(test & (kind == k) & dangerous)} for k in dict.fromkeys(kind[ids])}}

    rng = np.random.default_rng(0)
    boots = [rng.choice(ids, len(ids)) for _ in range(BOOT)]
    out: dict[str, Any] = {"n": int(test.sum()), "dangerous": int((test & dangerous).sum()), "silent": int(silent.sum()), "no_fit": int(np.isnan(pred).sum()),
                           "label_split_half_spearman": round(ceiling, 4), "label_ceiling": round(2 * ceiling / (1 + ceiling), 4),
                           "conditions": [{"kind": str(k), "delta": round(float(d), 4), "dangerous": bool(x), "silent": bool(s),
                                           "twin": None if np.isnan(p) else round(float(p), 4)} for k, d, x, s, p in zip(kind, delta, dangerous, silent, pred, strict=True)],
                           "twin": rates(pred), "lookup": {k: rates(v) for k, v in look.items()}}
    combos = test & np.isin(kind, ["double", "payload_fault"])
    for name, p in look.items():
        diff = [rho(pred[b], delta[b]) - rho(p[b], delta[b]) for b in boots]
        out[f"twin_minus_{name}"] = {"rho": round(rho(pred[ids], delta[ids]) - rho(p[ids], delta[ids]), 4), "ci95": np.round(np.nanquantile(diff, [0.025, 0.975]), 4).tolist()}
    t = out["twin"]
    out["verdicts"] = {"tw1": out["twin_minus_unseen"]["ci95"][0] > 0, "tw2": out["twin_minus_seen"]["ci95"][0] > -0.10,
                       "tw3": (t["dangerous_found"] or 0) >= 0.8 and (t["healthy_flagged"] or 0) <= 0.10 and (t["safe_changed_flagged"] or 0) <= 0.10,
                       "tw4": rho(pred[combos], delta[combos]) >= 0.5}
    out["combinations_spearman"] = round(rho(pred[combos], delta[combos]), 4)
    return out


def run(workers: int) -> None:
    result = {}
    for robot in ("h1", "g1"):
        saved = read_json(st.ROOT / f"identify-sensed2-{robot}.json")
        conds = saved["plan"]["conditions"][:TEST]
        fits = sn2.corrected([r[CONFIG] for r in saved["rows"]["rows"]], [r[CONFIG] for r in saved["rows"]["rows"][TEST:]])[:TEST]
        twins = [None if f["payload"] is None else twin(f) for f in fits]
        plan = {"robot": robot, "base": BASE[robot], "config": CONFIG, "conditions": conds, "twins": twins}
        tasks = [(robot, c, cond, twins[c], c == 0 or cond["kind"] != "healthy") for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"twin-{robot}.json", plan).collect_in("rows", tasks, record, workers)
        seeds = [BASE[robot] + off + i for off in (10_000, 20_000) for i in range(st.PUSHES)]
        reps = Checkpoint(st.ROOT / f"twin-healthy-{robot}.json", {"robot": robot, "replays": hb.REPLAYS}).collect_in(
            "rows", [(robot, s, k) for s in seeds for k in range(hb.REPLAYS + 1)], healthy, workers)
        chance = np.array(reps).reshape(2, st.PUSHES, hb.REPLAYS + 1).mean(2)
        result[robot] = analysed(robot, conds, rows, chance[0], chance[1])
        write_json(OUT, result)
        print(robot, {k: result[robot][k] for k in ("n", "dangerous", "label_ceiling", "verdicts")}, flush=True)
    write_json(OUT, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in result) for v in ("tw1", "tw2", "tw3", "tw4")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    run(parser.parse_args().workers)
