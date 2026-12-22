"""Stage MG: does a robot's response to a small, safe disturbance tell how much more often it would fall to a real push, with no fault
library? Each sampled robot from Stages ST, CO, BV and BM gets small command steps and small pushes; its scores are ranked against its
danger (Stage HB's) and against the 32 s look-up with the robot's change kind left out of the library. Protocol in report/notes.md.

    python -m robot.stages.margin --workers 18
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import build_episode
from robot.paths import RESULTS
from robot.stages import healthy_baseline as hb
from robot.stages.fault_library import first_windows, nearest, scale
from robot.stats import above, flag_rule
from robot.walker import CTRL_HZ, fallen

OUT, TRIALS = RESULTS / "margin.json", RESULTS / "margin-trials.json.gz"
BASE = {"h1": 10_000_000, "g1": 10_300_000}       # sample stream (BASE, 2); probe runs BASE + 100 × condition + 16 × (3 × arm + size) + k
ARMS = {"command": (0.5, 1.0, 1.5), "push": (0.2, 0.3, 0.4)}   # m/s: a command step held 1 s; a 200 ms pelvis force's impulse per kg
PROBES, REFERENCE, HEALTHY = 16, 36, 24           # runs per arm and size; healthy robots that set the scale and line; healthy test robots
PRE, AFTER, WATCH = CTRL_HZ, 2 * CTRL_HZ, 3 * CTRL_HZ  # rows read before and after the probe; rows watched for a fall
LINE, BOOT = 0.95, 2000                          # the healthy reference quantile a flag must pass; bootstrap draws
POOL = {"{}": ("strength", "friction"), "calibration-{}": ("offset",), "benign-{}": ("floor", "slope", "payload", "all"), "benign-masses-{}": ("masses",)}
TAKE = {"strength": 60, "friction": 60, "offset": 60, "floor": 24, "slope": 24, "payload": 24, "all": 24, "masses": 24}
CHANGES = ("floor", "slope", "payload", "masses")


def kinds(condition: dict[str, Any]) -> set[str]:
    """What is changed: fault kinds and healthy-robot changes; empty for a healthy robot."""
    faults = {f["kind"] for f in condition.get("faults", [condition]) if f.get("joint") is not None}
    return faults | {k for k in condition.get("benign", {}) if k in CHANGES}


def judged(robot: str) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Every Stage HB stage's saved runs and its conditions judged against the averaged healthy fall chance, as Stage HB did."""
    falls, out, i = read_json(st.ROOT / f"healthy-baseline-{robot}.json")["rows"]["rows"], {}, 0
    for name, res in hb.STAGES:
        saved = read_json(st.ROOT / f"{name.format(robot)}.json")
        reps = np.array(falls[i : i + st.PUSHES * hb.REPLAYS]).reshape(st.PUSHES, hb.REPLAYS)
        i += st.PUSHES * hb.REPLAYS
        chance = (np.array(saved["rows"]["rows"][0]["falls"]) + reps.sum(1)) / (1 + hb.REPLAYS)
        out[name] = (saved, hb.rejudged(saved, chance, read_json(res)[robot]["conditions"]))
    return out


def sample(robot: str, stages: dict[str, Any]) -> list[dict[str, Any]]:
    """REFERENCE + HEALTHY healthy robots, then TAKE[kind] silent robots of each kind drawn without replacement."""
    rng, out = np.random.default_rng([BASE[robot], 2]), [{"joint": None, "kind": "healthy", "level": 1.0}] * (REFERENCE + HEALTHY)
    for name, wanted in POOL.items():
        conds, per = stages[name][0]["plan"]["conditions"], stages[name][1]
        for kind in wanted:
            ids = [i for i, c in enumerate(conds) if c["kind"] == kind and per[i]["silent"]]
            out += [conds[i] | {"stage": name, "index": int(i)} for i in sorted(rng.choice(ids, min(TAKE[kind], len(ids)), replace=False))]
    return out


def probed(task: tuple[str, dict[str, Any], str, float, int]) -> list[float | None]:
    """One probe run: [fell within WATCH of the probe (then no readings), peak sensed tilt rise, mean roll-pitch gyro rise, peak leg torque command / limit]."""
    robot, condition, arm, size, seed = task
    w = st.damaged(robot, condition)
    run = build_episode(w, seed, size if arm == "push" else None, True)
    base, at = w.cmd.copy(), run.at
    jolt = base.copy()
    jolt[:2] = np.clip(base[:2] + size * np.array([np.cos(run.angle), np.sin(run.angle)]), -1, 1)
    limit = w.torque_limit[w.model.actuator_trnid[: w.legs, 0], 1]
    tilt, gyro, effort = [], [], []
    for i in range(at + WATCH):
        if arm == "command":
            w.cmd = jolt if at <= i < at + CTRL_HZ else base
        row = run.step()
        if fallen(row["height"], row["tilt"], w.fall_height):
            return [1.0, None, None, None]                    # null in JSON; nan when scored
        if i >= at - PRE:
            tilt.append(np.arccos(np.clip(-row["gravity"][2], -1, 1)))
            gyro.append(np.linalg.norm(row["gyro"][:2]))
            effort.append(np.max(np.abs(w.data.ctrl[: w.legs]) / limit))
    t, g = np.convolve(tilt, np.ones(5) / 5, "same"), np.array(gyro)
    return [0.0, float(t[PRE : PRE + AFTER].max() - t[:PRE].mean()), float(g[PRE : PRE + AFTER].mean() - g[:PRE].mean()), float(max(effort[PRE : PRE + AFTER]))]


def record(task: tuple[str, int, dict[str, Any]]) -> dict[str, Any]:
    robot, c, condition = task
    runs = {arm: [[probed((robot, condition, arm, size, BASE[robot] + 100 * c + PROBES * (3 * a + s) + k)) for k in range(PROBES)]
                  for s, size in enumerate(sizes)] for a, (arm, sizes) in enumerate(ARMS.items())}
    return {"condition": c, "runs": runs}


def scored(rows: list[dict[str, Any]], arm: str, sizes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Each robot's score, the mean over sizes and features of its upright probes' mean feature scaled by the reference healthy robots, and whether any probe fell."""
    r = np.array([[row["runs"][arm][s] for s in sizes] for row in rows], float)   # robot, size, probe, (fell, features)
    fell = np.any(r[..., 0], axis=(1, 2))
    m = np.nanmean(r[..., 1:], 2)
    ref = m[:REFERENCE]
    return np.nanmean((m - np.nanmean(ref, 0)) / (np.nanstd(ref, 0) + 1e-12), (1, 2)), fell


def library(stages: dict[str, Any], mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[set[str]], list[tuple[str, int]]]:
    """Every recorded non-twin robot of Stage HB's stages: its first 32 s window, Δ, change kinds and (stage, index)."""
    z, d, k, ids = [], [], [], []
    for name, (saved, per) in stages.items():
        conds = saved["plan"]["conditions"]
        keep = [i for i, c in enumerate(conds) if c["kind"] != "twin"]
        z.append(first_windows([saved["rows"]["rows"][i] for i in keep], 32, mu, sd))
        d += [per[i]["delta"] for i in keep]
        k += [kinds(conds[i]) for i in keep]
        ids += [(name, i) for i in keep]
    return np.vstack(z), np.array(d), k, ids


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)  # type: ignore[attr-defined]


def measured(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]], stages: dict[str, Any]) -> dict[str, Any]:
    """Everything the verdicts are read from, small enough to publish: the robots, their probe runs, each test robot's Stage HB danger,
    and the look-up's predictions for the test robots and for Stage ST's healthy robots (made from the stages' full walks)."""
    test = list(range(REFERENCE + HEALTHY, len(conds)))
    per = [stages[conds[c]["stage"]][1][conds[c]["index"]] for c in test]
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    z_lib, d_lib, k_lib, id_lib = library(stages, mu, sd)
    where = {x: i for i, x in enumerate(id_lib)}
    z = z_lib[[where[(conds[c]["stage"], conds[c]["index"])] for c in test]]
    lookups = {}
    for name, unseen in (("seen", False), ("unseen", True)):
        pred = np.full(len(test), np.nan)
        for j, c in enumerate(test):
            own, ks = where[(conds[c]["stage"], conds[c]["index"])], kinds(conds[c])
            keep = np.array([i != own and not (unseen and k & ks) for i, k in enumerate(k_lib)])
            pred[j] = nearest(z_lib[keep], d_lib[keep], z[j : j + 1])[0]
        lookups[name] = pred
    st_rows = stages["{}"][0]["rows"]["rows"]
    st_healthy = [i for i, c in enumerate(stages["{}"][0]["plan"]["conditions"]) if c["kind"] == "healthy"]
    healthy_lookup = [nearest(np.delete(z_lib, where[("{}", i)], 0), np.delete(d_lib, where[("{}", i)]), first_windows([st_rows[i]], 32, mu, sd))[0] for i in st_healthy]
    return {"conditions": conds, "rows": rows, "labels": [{"delta": p["delta"], "dangerous": p["dangerous"]} for p in per],
            "lookup": {k: [None if np.isnan(x) else float(x) for x in v] for k, v in lookups.items()}, "healthy_lookup": [None if np.isnan(x) else float(x) for x in healthy_lookup]}


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    conds, rows = t["conditions"], t["rows"]
    test = list(range(REFERENCE + HEALTHY, len(conds)))
    delta, dangerous = np.array([p["delta"] for p in t["labels"]]), np.array([p["dangerous"] for p in t["labels"]])
    kind = [conds[c]["kind"] for c in test]
    safe_changed = np.array([k in ("floor", "slope", "payload", "all", "masses") for k in kind]) & ~dangerous
    lookups = {k: np.array(v, float) for k, v in t["lookup"].items()}
    healthy_lookup = np.array(t["healthy_lookup"], float)

    of = {k: np.array([x == k for x in kind]) for k in dict.fromkeys(kind)}

    def rates(hit: np.ndarray, healthy: np.ndarray) -> dict[str, Any]:
        def share(m: np.ndarray) -> float | None:
            return round(float(np.mean(hit[m])), 4) if m.any() else None
        return {"dangerous_found": share(dangerous), "healthy_flagged": round(float(np.mean(healthy)), 4), "safe_changed_flagged": share(safe_changed),
                "by_kind": {k: {"n": int(m.sum()), "dangerous": int(dangerous[m].sum()), "found": share(m & dangerous), "safe_flagged": share(m & ~dangerous)}
                            for k, m in of.items()}}

    rng = np.random.default_rng(0)
    boots = [rng.integers(len(test), size=len(test)) for _ in range(BOOT)]
    out: dict[str, Any] = {"n": len(test), "dangerous": int(dangerous.sum()), "kinds": {k: int(m.sum()) for k, m in of.items()},
                           "lookup": {name: {"spearman": round(rho(p, delta), 4)} | rates(above(p, 0.05), above(np.array(healthy_lookup), 0.05)) for name, p in lookups.items()},
                           "arms": {}}
    for arm, sizes in ARMS.items():
        res: dict[str, Any] = {}
        for label, pick in [("all", [0, 1, 2])] + [(str(size), [s]) for s, size in enumerate(sizes)]:
            z, fell = scored(rows, arm, pick)
            line = float(np.quantile(z[:REFERENCE][~fell[:REFERENCE]], LINE))
            hit, score = fell | (z > line), np.where(fell, np.inf, z)      # a fall during the probe is the highest danger
            s = score[REFERENCE + HEALTHY :]
            diff = [rho(s[b], delta[b]) - rho(lookups["unseen"][b], delta[b]) for b in boots]
            res[label] = {"spearman": round(rho(s, delta), 4), "ci95": np.round(np.nanquantile([rho(s[b], delta[b]) for b in boots], [0.025, 0.975]), 4).tolist(),
                          "minus_unseen_lookup": round(rho(s, delta) - rho(lookups["unseen"], delta), 4), "minus_unseen_ci95": np.round(np.nanquantile(diff, [0.025, 0.975]), 4).tolist(),
                          "probe_fell": {"healthy": round(float(fell[: REFERENCE + HEALTHY].mean()), 4), "changed": round(float(fell[REFERENCE + HEALTHY :].mean()), 4)}}
            res[label] |= rates(hit[REFERENCE + HEALTHY :], hit[REFERENCE : REFERENCE + HEALTHY])
        healthy_runs = np.array([row["runs"][arm] for row in rows[: REFERENCE + HEALTHY]], float)[..., 0]
        res["healthy_probe_falls_by_size"] = np.round(healthy_runs.mean((0, 2)), 4).tolist()
        a = res["all"]
        res["verdicts"] = {"mg1": a["minus_unseen_ci95"][0] > 0, "mg2": a["spearman"] >= 0.5,
                           "mg3": flag_rule(a["dangerous_found"], a["healthy_flagged"], a["safe_changed_flagged"]),
                           "mg4": max(res["healthy_probe_falls_by_size"]) <= 0.01}
        out["arms"][arm] = res
    return out


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        stages = judged(robot)
        conds = sample(robot, stages)
        plan = {"robot": robot, "base": BASE[robot], "arms": ARMS, "probes": PROBES, "conditions": conds}
        rows = Checkpoint(st.ROOT / f"margin-{robot}.json", plan).collect_in("rows", [(robot, c, cond) for c, cond in enumerate(conds)], record, workers)
        trials[robot] = measured(robot, conds, rows, stages)
        result[robot] = analysed(trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, result[robot]["lookup"]["unseen"]["spearman"], {a: (r["all"]["spearman"], r["verdicts"]) for a, r in result[robot]["arms"].items()}, flush=True)
    verdicts = {arm: {v: all(result[r]["arms"][arm]["verdicts"][v] for r in result) for v in ("mg1", "mg2", "mg3", "mg4")} for arm in ARMS}
    write_json(OUT, result | {"verdicts": verdicts, "continue": any(v["mg1"] and v["mg2"] for v in verdicts.values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    run(parser.parse_args().workers)
