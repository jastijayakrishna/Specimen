"""Stage BL: known-harmless changes (Stages BV and BM) added to the fault library, tested on fresh changed healthy robots and fresh
faults. Protocol in report/notes.md.

    python -m robot.stages.benign_library --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages import benign as bv
from robot.stages import benign_masses as bm
from robot.stages import mixed_faults as mx
from robot.stages.fault_library import first_windows, nearest, scale, scored
from robot.stats import above

OUT = RESULTS / "benign-library.json"
BASE = {"h1": 6_900_000, "g1": 7_200_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition
FAULTS = 96


def conditions(robot: str, torque: list[float]) -> list[dict[str, Any]]:
    """24 healthy; 24 of each of Stage BV's changes, each robot with its own mass seed; then FAULTS one-joint faults drawn as in Stage MX."""
    rng = np.random.default_rng([BASE[robot], 1])
    healthy = {"joint": None, "kind": "healthy", "level": 1.0}
    out = [healthy] * st.HEALTHY
    for kind in bv.KINDS:
        for _ in range(bv.EACH):
            out.append(healthy | {"kind": kind, "benign": bv.variation(rng, kind, BASE[robot] + 1_000 * len(out))})
    for _ in range(FAULTS):
        fault = mx.one(rng, int(rng.integers(len(torque))), torque)
        out.append({"joint": fault["joint"], "kind": fault["kind"], "faults": [fault]})
    return out


def harmless(robot: str, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stage BV's and BM's changed healthy robots, without their twins, with their Δ."""
    z, d = [], []
    for name, out in ((f"benign-{robot}", bv.OUT), (f"benign-masses-{robot}", bm.OUT)):
        saved = read_json(st.ROOT / f"{name}.json")
        keep = [i for i, c in enumerate(saved["plan"]["conditions"]) if c["kind"] in bv.KINDS]
        w = first_windows([saved["rows"]["rows"][i] for i in keep], 32, mu, sd)
        delta = np.array([read_json(out)[robot]["conditions"][i]["delta"] for i in keep])
        ok = ~np.isnan(w).any(1)
        z.append(w[ok])
        d.append(delta[ok])
    return np.vstack(z), np.concatenate(d)


def analysed(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    per = st.judged(read_json(st.OUT)[robot]["joints"], conds, rows)
    delta, dangerous, kind = np.array([p["delta"] for p in per]), np.array([p["dangerous"] for p in per]), [c["kind"] for c in conds]
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    z = first_windows(rows, 32, mu, sd)
    z_lib, d_lib = bv.library(robot, mu, sd)
    z_ok, d_ok = harmless(robot, mu, sd)
    looks = {"with_harmless": nearest(np.vstack([z_lib, z_ok]), np.r_[d_lib, d_ok], z), "faults_only": nearest(z_lib, d_lib, z)}
    ok = ~np.any(np.isnan(z), axis=1)
    healthy = [i for i, k in enumerate(kind) if k == "healthy"]
    changed = [i for i, k in enumerate(kind) if k in bv.KINDS and ok[i]]
    faults = [i for i, k in enumerate(kind) if k not in ("healthy", *bv.KINDS)]
    out: dict[str, Any] = {"conditions": per, "changed_dangerous": int(dangerous[changed].sum())}
    for name, pred in looks.items():
        safe = [i for i in changed if not dangerous[i]]
        out[name] = {"changed_safe_flagged": round(float(np.mean(above(pred[safe], bv.LINE))), 4),
                     "changed_dangerous_flagged": round(float(np.mean(above(pred[[i for i in changed if dangerous[i]]], bv.LINE))), 4) if dangerous[changed].any() else None,
                     "by_kind": {k: round(float(np.mean([above(pred[i], bv.LINE) for i in safe if kind[i] == k])), 4) if any(kind[i] == k for i in safe) else None for k in bv.KINDS},
                     "faults": scored(pred[healthy + faults], delta[healthy + faults], [per[i] for i in healthy + faults])}
    at = out["with_harmless"]
    return out | {"bl1": at["changed_safe_flagged"] <= 0.10, "bl2": mx.passes(at["faults"])}


def run(workers: int) -> None:
    result = {}
    for robot in ("h1", "g1"):
        conds = conditions(robot, read_json(st.ROOT / f"{robot}.json")["plan"]["torque"])
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c >= st.HEALTHY or c == 0, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"benign-library-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = analysed(robot, conds, rows)
        write_json(OUT, result)
        print(robot, {k: result[robot][k] for k in ("changed_dangerous", "bl1", "bl2")}, result[robot]["with_harmless"], flush=True)
    write_json(OUT, result | {"verdicts": {"bl1": all(r["bl1"] for r in result.values()), "bl2": all(r["bl2"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
