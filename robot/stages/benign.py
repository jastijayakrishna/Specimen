"""Stage BV: healthy robots under changes no fault library holds (floor friction, slope, payload, body masses). Does the 32 s look-up
call them fragile? And for a robot whose masses differ from the model, does comparing with its own first healthy walk help? Protocol in
report/notes.md.

    python -m robot.stages.benign --workers 16
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages import fault_pairs as mp
from robot.stages import mixed_faults as mx
from robot.stages.fault_library import first_windows, nearest, scale
from robot.stats import above, at_least

OUT = RESULTS / "benign.json"
BASE = {"h1": 5_700_000, "g1": 6_000_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition
KINDS, EACH, LINE = ("floor", "slope", "payload", "masses", "all"), 24, 0.05
MIRROR = {"hip_yaw_joint": -1, "hip_roll_joint": -1, "ankle_roll_joint": -1}


def variation(rng: np.random.Generator, kind: str, seed: int) -> dict[str, Any]:
    draw = {"floor": lambda: {"floor": round(float(rng.uniform(0.7, 1.3)), 4)},
            "slope": lambda: {"slope": round(float(rng.uniform(1, 3)), 4), "direction": round(float(rng.uniform(0, 2 * np.pi)), 4)},
            "payload": lambda: {"payload": round(float(rng.uniform(1, 3)), 4)},
            "masses": lambda: {"masses": seed}}
    if kind == "all":
        return {k: v for part in KINDS[:4] for k, v in draw[part]().items()}
    return draw[kind]()


def conditions(robot: str, torque: list[float]) -> list[dict[str, Any]]:
    """24 healthy; 24 of each kind of change; then each `masses` robot again with one fault drawn as in Stage MX."""
    rng = np.random.default_rng([BASE[robot], 1])
    healthy = {"joint": None, "kind": "healthy", "level": 1.0}
    out = [healthy] * st.HEALTHY
    for kind in KINDS:
        out += [healthy | {"kind": kind, "benign": variation(rng, kind, BASE[robot] + 1_000 * len(out))} for _ in range(EACH)]
    for c in [i for i, c in enumerate(out) if c["kind"] == "masses"]:
        fault = mx.one(rng, int(rng.integers(len(torque))), torque)
        out.append({"joint": fault["joint"], "kind": "twin", "faults": [fault], "benign": out[c]["benign"], "twin_of": c})
    return out


def library(robot: str, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every recorded condition of Stages ST, ST-F, CO, MX and MP that has a 32 s window."""
    z, delta, _ = mp.library(robot, 32, mu, sd)
    saved = first_windows(read_json(st.ROOT / f"pairs-{robot}.json")["rows"]["rows"], 32, mu, sd)
    d = np.array([p["delta"] for p in read_json(mp.OUT)[robot]["conditions"]])
    ok = ~np.any(np.isnan(saved), axis=1)
    return np.vstack([z, saved[ok]]), np.r_[delta, d[ok]]


def asymmetry(z: np.ndarray, names: list[str]) -> np.ndarray:
    """Left minus right (mirrored for roll and yaw) of each joint kind's scaled |gap| and signed gap."""
    legs, half = len(names), len(names) // 2
    m = np.array([MIRROR.get(st.joint_type(n), 1) for n in names[:half]])
    a, s = z[:, 1 : 1 + legs], z[:, 1 + legs : 1 + 2 * legs]
    return np.c_[a[:, :half] - a[:, half:], s[:, :half] - m * s[:, half:]]


def analysed(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = read_json(st.OUT)[robot]["joints"]
    per = st.judged(names, conds, rows)
    delta, dangerous, kind = np.array([p["delta"] for p in per]), np.array([p["dangerous"] for p in per]), [c["kind"] for c in conds]
    reference = read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"]
    mu, sd, _ = scale(reference)
    z = first_windows(rows, 32, mu, sd)
    z_lib, d_lib = library(robot, mu, sd)
    pred = nearest(z_lib, d_lib, z)
    ref = np.array([(w - mu) / sd for w in st.windows(reference, 32, limit=10**6)])
    a_ref = asymmetry(ref, names)
    half = len(a_ref) // 2
    a_mu, a_sd = a_ref[:half].mean(0), a_ref[:half].std(0) + 1e-9
    asym = np.full(len(z), np.nan)
    ok = ~np.any(np.isnan(z), axis=1)
    asym[ok] = np.mean(((asymmetry(z[ok], names) - a_mu) / a_sd) ** 2, 1)
    asym_line = float(np.quantile(np.mean(((a_ref[half:] - a_mu) / a_sd) ** 2, 1), 0.95))

    def flags(ids: list[int]) -> dict[str, Any]:
        ids = [i for i in ids if ok[i]]
        safe, risky = [i for i in ids if not dangerous[i]], [i for i in ids if dangerous[i]]

        def share(x: np.ndarray, ii: list[int]) -> float | None:
            return round(float(np.mean(x[ii])), 4) if ii else None

        return {"n": len(ids), "dangerous": len(risky), "mean_delta": round(float(delta[ids].mean()), 4) if ids else None,
                "lookup_flags_safe": share(above(pred, LINE), safe), "lookup_flags_dangerous": share(above(pred, LINE), risky),
                "asymmetry_flags_safe": share(asym > asym_line, safe), "asymmetry_flags_dangerous": share(asym > asym_line, risky)}

    out: dict[str, Any] = {"conditions": per, "predicted": [None if np.isnan(x) else round(float(x), 4) for x in pred], "asymmetry_line": round(asym_line, 4),
                           "by_kind": {k: flags([i for i, x in enumerate(kind) if x == k]) for k in ("healthy", *KINDS, "twin")}}
    out["benign"] = flags([i for i, x in enumerate(kind) if x in KINDS])
    twins = [i for i, x in enumerate(kind) if x == "twin" and ok[i] and ok[conds[i]["twin_of"]]]
    base = [conds[i]["twin_of"] for i in twins]
    healthy_mean = z[[i for i, x in enumerate(kind) if x == "healthy" and ok[i]]].mean(0)
    own = nearest(z_lib, d_lib, z[twins] - z[base] + healthy_mean)     # the twin's change from its own first healthy walk
    gain = delta[twins] - delta[base]
    out["twins"] = {"n": len(twins), "fault_dangerous_on_own_robot": int(np.sum(at_least(gain, st.DANGER))),
                    "spearman_raw": round(float(spearmanr(pred[twins], gain).statistic), 4),  # type: ignore[attr-defined]
                    "spearman_own_baseline": round(float(spearmanr(own, gain).statistic), 4),  # type: ignore[attr-defined]
                    "found_raw": round(float(np.mean(above(pred[twins][at_least(gain, st.DANGER)], LINE))), 4) if np.any(at_least(gain, st.DANGER)) else None,
                    "found_own_baseline": round(float(np.mean(above(own[at_least(gain, st.DANGER)], LINE))), 4) if np.any(at_least(gain, st.DANGER)) else None}
    return out | {"bv1": out["benign"]["lookup_flags_safe"] is not None and out["benign"]["lookup_flags_safe"] <= 0.10}


def run(workers: int) -> None:
    result = {}
    for robot in ("h1", "g1"):
        conds = conditions(robot, read_json(st.ROOT / f"{robot}.json")["plan"]["torque"])
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c >= st.HEALTHY or c == 0, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"benign-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = analysed(robot, conds, rows)
        write_json(OUT, result)
        print(robot, result[robot]["benign"], result[robot]["twins"], result[robot]["bv1"], flush=True)
    write_json(OUT, result | {"verdicts": {"bv1": all(r["bv1"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
