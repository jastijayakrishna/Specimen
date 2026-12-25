"""Stage HB: every stage's healthy pushes replayed with REPLAYS more sensor-noise streams, so each condition's danger is measured against
the healthy robot's fall chance per push instead of one noisy run; then Stage BL scored again with these dangers. Protocol in
report/notes.md.

    python -m robot.stages.healthy_baseline --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import HORIZON, build_episode
from robot.paths import RESULTS
from robot.stages import benign as bv
from robot.stages import benign_library as bl
from robot.stages import benign_masses as bm
from robot.stages import calibration as co
from robot.stages import fault_pairs as mp
from robot.stages import fresh_faults as ff
from robot.stages import mixed_faults as mx
from robot.stages.fault_library import first_windows, nearest, scale, scored
from robot.stats import above, at_least
from robot.walker import fallen

OUT, REPLAYS, FLIPS = RESULTS / "healthy-baseline.json", 8, 10_000
TRIALS = RESULTS / "hidden-danger-trials.json.gz"
STAGES = (("{}", st.OUT), ("fresh-{}", ff.OUT), ("calibration-{}", co.OUT), ("mixed-{}", mx.OUT), ("pairs-{}", mp.OUT),
          ("benign-{}", bv.OUT), ("benign-masses-{}", bm.OUT), ("benign-library-{}", bl.OUT))


def replayed(task: tuple[str, int, int]) -> int:
    """Whether the healthy walker falls to the push of `seed` with sensor-noise stream (seed, 4, k)."""
    robot, seed, k = task
    walker = st.damaged(robot, {"joint": None, "kind": "healthy"})
    run = build_episode(walker, seed, st.STRENGTH, True)
    walker.rng = np.random.default_rng([seed, 4, k])
    for _ in range(HORIZON):
        now = run.step(observe=False)
        if fallen(now["height"], now["tilt"], walker.fall_height):
            return 1
    return 0


def seeds(saved: dict[str, Any], robot: str) -> list[int]:
    base = saved["plan"].get("base", st.SEED[robot])
    return [base + 10_000 + i for i in range(st.PUSHES)]


def rejudged(saved: dict[str, Any], chance: np.ndarray, old: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each condition's Δ against the healthy fall chance per push; dangerous if Δ ≥ 0.10 with a two-sided sign-flip p < 0.05."""
    rows, signs = saved["rows"]["rows"], np.random.default_rng(0).choice([-1.0, 1.0], (FLIPS, st.PUSHES))
    out = []
    for row, p in zip(rows, old, strict=True):
        if row["falls"] is None:
            out.append(p | {"delta": 0.0, "dangerous": False})
            continue
        d = np.array(row["falls"]) - chance
        pval = (np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9) + 1) / (FLIPS + 1)
        out.append(p | {"delta": round(float(d.mean()), 6), "dangerous": bool(at_least(d.mean(), st.DANGER) and pval < 0.05)})
    return out


def rescored(robot: str, judged: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Stage BL's look-up and verdicts with every stage's Δ against the averaged healthy baseline."""
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    z_lib, d_lib = [], []
    for name, _ in STAGES[:-1]:
        saved = read_json(st.ROOT / f"{name.format(robot)}.json")
        keep = [i for i, c in enumerate(saved["plan"]["conditions"]) if c["kind"] != "twin"]
        if name.startswith("benign"):
            keep = [i for i in keep if saved["plan"]["conditions"][i]["kind"] in bv.KINDS]
        w = first_windows([saved["rows"]["rows"][i] for i in keep], 32, mu, sd)
        ok = ~np.isnan(w).any(1)
        z_lib.append(w[ok])
        d_lib.append(np.array([judged[name][i]["delta"] for i in keep])[ok])
    saved = read_json(st.ROOT / f"benign-library-{robot}.json")
    conds, per = saved["plan"]["conditions"], judged["benign-library-{}"]
    z = first_windows(saved["rows"]["rows"], 32, mu, sd)
    pred = nearest(np.vstack(z_lib), np.concatenate(d_lib), z)
    kind, dangerous, ok = [c["kind"] for c in conds], np.array([p["dangerous"] for p in per]), ~np.any(np.isnan(z), axis=1)
    healthy = [i for i, k in enumerate(kind) if k == "healthy"]
    safe = [i for i, k in enumerate(kind) if k in bv.KINDS and ok[i] and not dangerous[i]]
    faults = [i for i, k in enumerate(kind) if k not in ("healthy", *bv.KINDS)]
    delta = np.array([p["delta"] for p in per])
    out = {"changed_dangerous": int(sum(dangerous[i] for i, k in enumerate(kind) if k in bv.KINDS)),
           "changed_safe_flagged": round(float(np.mean(above(pred[safe], bv.LINE))), 4),
           "faults": scored(pred[healthy + faults], delta[healthy + faults], [per[i] for i in healthy + faults])}
    return out | {"bl1": out["changed_safe_flagged"] <= 0.10, "bl2": mx.passes(out["faults"])}


def hidden(robot: str, t: dict[str, Any]) -> dict[str, Any]:
    """Of the dangerous faults of each stage, how many never fell in quiet walking: against one healthy run, and against the averaged one."""
    names, out = read_json(st.OUT)[robot]["joints"], {}
    for stage, x in t.items():
        rows = [{"falls": None if f is None else [int(c) for c in f], "walks": [{"fell": q}]} for f, q in zip(x["falls"], x["quiet_falls"], strict=True)]
        single = st.judged(names, [{"joint": j} for j in x["joint"]], rows)
        averaged = rejudged({"rows": {"rows": rows}}, np.array(x["healthy_falls"]) / (1 + REPLAYS), single)
        out[stage] = {k: {"dangerous": sum(p["dangerous"] for p in per), "silent": sum(p["dangerous"] and p["silent"] for p in per)}
                      for k, per in (("single_run", single), ("averaged", averaged))}
    return out


def run(workers: int) -> None:
    result, trials = {}, {}
    for robot in ("h1", "g1"):
        stages = {name: read_json(st.ROOT / f"{name.format(robot)}.json") for name, _ in STAGES}
        tasks = [(robot, s, k) for name in stages for s in seeds(stages[name], robot) for k in range(1, REPLAYS + 1)]
        falls = Checkpoint(st.ROOT / f"healthy-baseline-{robot}.json", {"robot": robot, "replays": REPLAYS}).collect_in("rows", tasks, replayed, workers)
        out, judged, i = {"stages": {}}, {}, 0
        trials[robot] = {}
        for name, res in STAGES:
            saved = stages[name]
            reps = np.array(falls[i : i + st.PUSHES * REPLAYS]).reshape(st.PUSHES, REPLAYS)
            i += st.PUSHES * REPLAYS
            chance = (np.array(saved["rows"]["rows"][0]["falls"]) + reps.sum(1)) / (1 + REPLAYS)
            old = read_json(res)[robot]["conditions"]
            if not name.startswith("benign"):
                rows = saved["rows"]["rows"]
                trials[robot][name.replace("{}", "").strip("-") or "stethoscope"] = {
                    "joint": [c["joint"] for c in saved["plan"]["conditions"]], "falls": [None if r["falls"] is None else "".join(str(int(f)) for f in r["falls"]) for r in rows],
                    "quiet_falls": [sum(int(w["fell"]) for w in r["walks"]) for r in rows], "healthy_falls": (np.array(rows[0]["falls"], int) + reps.sum(1)).tolist()}
            judged[name] = rejudged(saved, chance, old)
            out["stages"][name.format(robot)] = {"single_run": round(float(np.mean(saved["rows"]["rows"][0]["falls"])), 4),
                                                 "averaged": round(float(chance.mean()), 4),
                                                 "dangerous_before": sum(p["dangerous"] for p in old), "dangerous_after": sum(p["dangerous"] for p in judged[name])}
        out["stage_bl"], out["hidden"] = rescored(robot, judged), hidden(robot, trials[robot])
        result[robot] = out
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, out["stages"], out["stage_bl"], flush=True)
    write_json(OUT, result | {"verdicts": {"hb1": all(r["stage_bl"]["bl1"] and r["stage_bl"]["bl2"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
