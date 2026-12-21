"""Stage TF: the twin's remaining failures fixed. A friction range: twins of known friction, identified exactly as the robots are,
show which frictions a robot's quiet walking cannot tell apart, and the twin at the top of that range is pushed as well. More twin
pushes where a twin's interval straddles the flag line. On Stage TW2's and TP2's robots and a fresh cohort of stiff knees and
ankles. Protocol in report/notes.md.

    python -m robot.twin_fix --workers 18
"""

import argparse
from typing import Any

import numpy as np

from robot import certify as pb
from robot import healthy_baseline as hb
from robot import identify_sensed2 as sn2
from robot import stethoscope as st
from robot import twin as tw
from robot import twin_mismatch as tm
from robot.checkpoint import Checkpoint, read_json, read_trials, write_json, write_trials
from robot.paths import RESULTS
from robot.stats import above, flag_rule

OUT, TRIALS = RESULTS / "twin-fix.json", RESULTS / "twin-fix-trials.json.gz"
LEVELS, REPEATS, SDS, BLOCK, MOST = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3), 4, 2.0, 160, 640
CURVE, FRESH, FRESH_N = 1000, 1500, 48                     # condition indices of the curve's and the fresh cohort's walks: fresh seeds
STIFF = {"h1": (3, 4, 8, 9), "g1": (3, 4, 5, 9, 10, 11)}    # knee and ankle joints


def more(task: tuple[str, dict[str, Any], int]) -> list[int]:
    """A twin's pushes of block b (b = 1, 2, 3: twin seeds 160-639)."""
    robot, twin, b = task
    return [st.pushed((robot, twin, tw.BASE[robot] + 20_000 + i)) for i in range(b * BLOCK, (b + 1) * BLOCK)]


def healthy(task: tuple[str, int, int, str]) -> int:
    robot, seed, k, model = task
    return tw.healthy((robot, seed, k)) if model == "exact" else tm.healthy(task)


def chances(robot: str, model: str, first: list[float], workers: int) -> np.ndarray:
    """The healthy fall chance on all MOST twin seeds: the stage's own on the first 160, Stage HB's 9 streams on the rest."""
    seeds = [tw.BASE[robot] + 20_000 + i for i in range(BLOCK, MOST)]
    reps = Checkpoint(st.ROOT / f"twinfix-healthy-{model}-{robot}.json", {"robot": robot, "model": tm.wrong(robot, model), "seeds": seeds}).collect_in(
        "rows", [(robot, s, k, model) for s in seeds for k in range(hb.REPLAYS + 1)], healthy, workers)
    return np.r_[first, np.array(reps).reshape(len(seeds), hb.REPLAYS + 1).mean(1)]


def interval(falls: list[int], chance: np.ndarray) -> tuple[float, float]:
    d = np.array(falls) - chance[: len(falls)]
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - half, d.mean() + half


def straddles(falls: list[int], chance: np.ndarray) -> bool:
    lo, hi = interval(falls, chance)
    return not above(lo, tw.LINE) and not above(tw.LINE, hi)


def extended(robot: str, label: str, twins: list[Any], falls: list[Any], chance: np.ndarray, use: np.ndarray, workers: int) -> list[Any]:
    """Each used twin pushed in further blocks of 160 while its interval straddles the line, up to MOST pushes."""
    falls = [None if f is None else list(f) for f in falls]
    for b in range(1, MOST // BLOCK):
        todo = [i for i in np.flatnonzero(use) if falls[i] is not None and len(falls[i]) == b * BLOCK and straddles(falls[i], chance)]
        rows = Checkpoint(st.ROOT / f"twinfix-more-{label}-{robot}-{b}.json", {"robot": robot, "twins": [twins[i] for i in todo]}).collect_in(
            "rows", [(robot, twins[i], b) for i in todo], more, workers)
        for i, r in zip(todo, rows, strict=True):
            falls[i] += r
    return falls


def curve(robot: str, torque: list[float], calibration: list[dict[str, Any]], workers: int) -> dict[str, Any]:
    """Healthy twins with friction on one joint at each level, identified as the robots are: joint j's reading and whether all walks ran."""
    n = len(torque)
    conds = [{"joint": None, "kind": "identified", "faults": [{"joint": j, "kind": "friction", "friction_nm": round(lv * torque[j], 5)}]}
             for j in range(n) for lv in LEVELS for _ in range(REPEATS)]
    raw = Checkpoint(st.ROOT / f"twinfix-curve-{robot}.json", {"robot": robot, "conditions": conds}).collect_in(
        "fits", [(robot, CURVE + c, cond, torque, "exact") for c, cond in enumerate(conds)], tm.fitted, workers)
    fits = sn2.corrected(raw, calibration)
    shape = (n, len(LEVELS), REPEATS)
    reading = np.array([np.nan if f["payload"] is None else f["friction"][c // (len(LEVELS) * REPEATS)] for c, f in enumerate(fits)]).reshape(shape)
    whole = np.array([all(x >= tw.FULL_WALK for x in f["walked"]) for f in fits]).reshape(shape)
    return {"reading": reading.tolist(), "whole": whole.tolist()}


def tops(fit: dict[str, Any] | None, c: dict[str, Any], torque: list[float]) -> dict[int, float]:
    """The joints whose highest friction consistent with the robot's reading (within SDS pooled sd, all walks run) is ≥ 1× their torque."""
    if fit is None or fit["payload"] is None:
        return {}
    reading, whole, out = np.array(c["reading"]), np.array(c["whole"]), {}
    for j, r in enumerate(fit["friction"]):
        mean, sd = np.nanmean(reading[j], 1), np.nanmean(np.nanstd(reading[j], 1, ddof=1))
        ok = [k for k in range(len(LEVELS)) if whole[j, k].all() and abs(r - mean[k]) <= SDS * sd]
        if ok and LEVELS[max(ok)] >= 1:
            out[j] = round(LEVELS[max(ok)] * torque[j], 5)
    return out


def worst(fit: dict[str, Any] | None, top: dict[int, float]) -> dict[str, Any] | None:
    if not top or fit is None:
        return None
    return tw.twin(fit | {"friction": [max(f, top.get(j, f)) for j, f in enumerate(fit["friction"])]})


def fresh(robot: str, torque: list[float]) -> list[dict[str, Any]]:
    rng = np.random.default_rng([tw.BASE[robot], 7])
    out = []
    for _ in range(FRESH_N):
        j, level = int(rng.choice(STIFF[robot])), round(float(rng.uniform(1, 2)), 4)
        out.append({"joint": j, "kind": "friction", "faults": [{"joint": j, "kind": "friction", "level": level, "friction_nm": round(level * torque[j], 4)}]})
    return out


def delta(falls: list[int] | None, chance: np.ndarray, no_fit: float = 1.0) -> float:
    return no_fit if falls is None else float(np.mean(np.array(falls) - chance[: len(falls)]))


def share(x: np.ndarray, m: np.ndarray) -> float | None:
    return round(float(x[m].mean()), 4) if m.any() else None


def analysed(t_tw: dict[str, Any], t_tp: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    s, chance, tp_chance = tw.sample(t_tw), np.array(t["chance"]), np.array(t["tp_chance"])
    kind, dangerous, test = s["kind"], s["dangerous"], s["test"]
    point = np.array([delta(f, chance) for f in t["twin_falls"]])
    flag = above(point, tw.LINE)
    cant = ~flag & above(np.array([-1.0 if f is None else delta(f, chance) for f in t["worst_falls"]]), tw.LINE)
    either, healthy = flag | cant, kind == "healthy"
    out: dict[str, Any] = {"tw2": {"found": share(either, test & dangerous), "flagged_found": share(flag, test & dangerous),
                                   "healthy": share(either, healthy), "safe_changed": share(either, s["safe"]),
                                   "not_ruled_out": {"dangerous": int((cant & test & dangerous).sum()), "others": int((cant & test & ~dangerous).sum())},
                                   "precision": share(dangerous, test & flag), "precision_either": share(dangerous, test & either),
                                   "pushes_added": int(sum(len(f) - BLOCK for f in t["twin_falls"] if f is not None)),
                                   "worst_twins": int(sum(f is not None for f in t["worst_falls"]))}}
    out["tw2"]["tf1"] = all(x is not None for x in out["tw2"].values()) and out["tw2"]["found"] >= 0.9 and out["tw2"]["healthy"] <= 0.1 and out["tw2"]["safe_changed"] <= 0.1

    tp = np.array([delta(f, tp_chance) for f in t["tp_falls"]])
    rates = tw.rates(tp, s)
    out["tp2"] = {"twin": {k: rates[k] for k in ("spearman", "dangerous_found", "healthy_flagged", "safe_changed_flagged")}, "tf3": tw.met(rates)}

    f = t["fresh"]
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (hb.FLIPS, st.PUSHES))
    fd = np.array([tw.danger(x, np.array(t_tw["chance"]), signs)[1] for x in f["falls"]])
    silent = np.array(f["silent"])
    fpoint = np.array([delta(x, chance) for x in f["twin_falls"]])
    fflag = above(fpoint, tw.LINE)
    fcant = ~fflag & above(np.array([-1.0 if x is None else delta(x, chance) for x in f["worst_falls"]]), tw.LINE)
    m = silent & fd
    first = above(np.array([delta(None if x is None else x[:BLOCK], chance) for x in f["twin_falls"]]), tw.LINE)
    out["fresh"] = {"n": len(fd), "silent": int(silent.sum()), "dangerous_silent": int(m.sum()), "found": share(fflag | fcant, m),
                    "point_twin_found": share(first, m), "others_flagged_or_not_ruled_out": share(fflag | fcant, silent & ~fd)}
    out["fresh"]["tf2"] = out["fresh"]["found"] is not None and out["fresh"]["found"] >= 0.8

    clear = np.array([f is not None and above(tw.LINE, interval(f, chance)[1]) for f in t["twin_falls"]]) & ~cant
    ids, label = s["ids"], dangerous[s["ids"]]
    falls = [np.array(t_tw["falls"][0] if x is None else x, float) for x in t_tw["falls"]]
    seq = np.array([pb.sequential(falls[i], np.array(t_tw["chance"]), st.PUSHES) for i in ids])
    tri = pb.scored(seq[:, 0].astype(bool) & ~clear[ids], np.where(clear[ids], 0, seq[:, 1]), label) | {"twin_cleared": int(clear[ids].sum())}
    out["triage"] = tri | {"tf4": tri["mean_pushes"] <= 40 and flag_rule(tri["found"], tri["others_called_share"])}
    return out


def run(workers: int) -> None:
    t_tw, t_tp = read_trials(tw.TRIALS2), read_trials(tm.files("tp2")[1])
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        calibration = tm.fits(robot, "exact", workers)[tw.TEST :]
        c = curve(robot, torque, calibration, workers)
        s = tw.sample(t_tw[robot])
        use = s["test"] | (s["kind"] == "healthy")
        chance = chances(robot, "exact", t_tw[robot]["twin_chance"], workers)
        twins = read_json(st.ROOT / f"twin2-{robot}.json")["plan"]["twins"]
        twin_falls = extended(robot, "tw2", twins, t_tw[robot]["twin_falls"], chance, use, workers)
        fits = t_tw[robot]["fits"]
        worsts = [worst(f, tops(f, c, torque)) if use[i] else None for i, f in enumerate(fits)]
        worst_rows = Checkpoint(st.ROOT / f"twinfix-worst-tw2-{robot}.json", {"robot": robot, "twins": worsts}).collect_in("rows", [(robot, x) for x in worsts], tm.pushed, workers)

        tp_twins = read_json(st.ROOT / f"twin2-tp2-pushes-{robot}.json")["plan"]["twins"]
        tp_chance = chances(robot, "physics", t_tp[robot]["chance"], workers)
        tp_falls = extended(robot, "tp2", tp_twins, t_tp[robot]["twin_falls"], tp_chance, use, workers)

        conds = fresh(robot, torque)
        raw = Checkpoint(st.ROOT / f"twinfix-fresh-fits-{robot}.json", {"robot": robot, "conditions": conds}).collect_in(
            "fits", [(robot, FRESH + i, cond, torque, "exact") for i, cond in enumerate(conds)], tm.fitted, workers)
        ffits = sn2.corrected(raw, calibration)
        ftwins = [None if f["payload"] is None else tw.twin(f) for f in ffits]
        rows = Checkpoint(st.ROOT / f"twinfix-fresh-{robot}.json", {"robot": robot, "base": tw.BASE[robot], "conditions": conds, "twins": ftwins}).collect_in(
            "rows", [(robot, FRESH + i, cond, ftwins[i], True) for i, cond in enumerate(conds)], tw.record, workers)
        silent = [not any(w["fell"] for w in r["walks"]) for r in rows]
        fext = extended(robot, "fresh", ftwins, [r["twin_falls"] for r in rows], chance, np.array(silent), workers)
        fworst = [worst(f, tops(f, c, torque)) if silent[i] else None for i, f in enumerate(ffits)]
        fworst_rows = Checkpoint(st.ROOT / f"twinfix-worst-fresh-{robot}.json", {"robot": robot, "twins": fworst}).collect_in(
            "rows", [(robot, x) for x in fworst], tm.pushed, workers)

        trials[robot] = {"curve": c, "chance": chance.tolist(), "twin_falls": twin_falls, "worst_falls": worst_rows, "tp_chance": tp_chance.tolist(),
                         "tp_falls": tp_falls, "fresh": {"conditions": conds, "fits": ffits, "falls": [r["falls"] for r in rows], "silent": silent,
                                                          "twin_falls": fext, "worst_falls": fworst_rows}}
        result[robot] = analysed(t_tw[robot], t_tp[robot], trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, result[robot], flush=True)
    write_json(OUT, result | {"verdicts": {v: all(result[r][k][v] for r in ("h1", "g1"))
                                           for k, v in (("tw2", "tf1"), ("fresh", "tf2"), ("tp2", "tf3"), ("triage", "tf4"))}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    run(parser.parse_args().workers)
