"""Stage MX: one library of all three simulated fault kinds (Stages ST, ST-F, CO), tested on fresh faults of any kind, one or two at a
time. Protocol in report/notes.md.

    python -m robot.stages.mixed_faults --workers 16
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import binomtest

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages import calibration as co
from robot.stages import fresh_faults as ff
from robot.stages.fault_library import SECONDS, first_windows, nearest, scale, scored
from robot.stats import above

OUT = RESULTS / "mixed-faults.json"
BASE = {"h1": 4_500_000, "g1": 4_800_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition
SINGLE = 144                                      # then 72 conditions with two faults in different joints


def one(rng: np.random.Generator, joint: int, torque: list[float]) -> dict[str, Any]:
    kind = ("strength", "friction", "offset")[rng.integers(3)]
    level = {"strength": rng.uniform(0.3, 1.0), "friction": rng.uniform(0, 2), "offset": rng.uniform(-co.OFFSET, co.OFFSET)}[kind]
    return {"joint": joint, "kind": kind, "level": round(float(level), 4), "friction_nm": round(float(level) * torque[joint], 4) if kind == "friction" else 0.0}


def conditions(robot: str, torque: list[float], base: int | None = None, single: int = SINGLE) -> list[dict[str, Any]]:
    rng = np.random.default_rng([BASE[robot] if base is None else base, 1])
    out = [{"joint": None, "kind": "healthy", "level": 1.0}] * st.HEALTHY
    for c in range(st.CONDITIONS - st.HEALTHY):
        faults = [one(rng, int(j), torque) for j in rng.choice(len(torque), 1 if c < single else 2, replace=False)]
        out.append({"joint": faults[0]["joint"], "kind": faults[0]["kind"] if len(faults) == 1 else "double", "faults": faults})
    return out


def masked(per: list[dict[str, Any]]) -> dict[str, Any]:
    dangerous = [p for p in per if p["dangerous"]]
    silent = sum(p["silent"] for p in dangerous)
    return {"dangerous": len(dangerous), "silent": silent, "ci95": np.round(binomtest(silent, len(dangerous)).proportion_ci(), 4).tolist() if dangerous else None}


def passes(at: dict[str, Any]) -> bool:
    return at["spearman_silent"] >= 0.5 and at["ci95"][0] > 0.3 and at["silent_dangerous_found"] >= 0.8 and at["healthy_flagged"] <= 0.10


def analysed(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage, fresh, calib = read_json(st.OUT)[robot], read_json(ff.OUT)[robot], read_json(co.OUT)[robot]
    libraries = [(read_json(st.ROOT / f"{name}.json")["rows"]["rows"], result["conditions"])
                 for name, result in ((robot, stage), (f"fresh-{robot}", fresh), (f"calibration-{robot}", calib))]
    per = st.judged(stage["joints"], conds, rows)
    delta, kind = np.array([p["delta"] for p in per]), [c["kind"] for c in conds]
    subsets = {"single": [i for i, k in enumerate(kind) if k not in ("healthy", "double")], "double": [i for i, k in enumerate(kind) if k == "double"]}
    healthy = [i for i, k in enumerate(kind) if k == "healthy"]
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    out: dict[str, Any] = {"conditions": per, "masking": {name: masked([per[i] for i in ids]) for name, ids in subsets.items()}}
    for s in SECONDS:
        z = first_windows(rows, s, mu, sd)
        zl = [first_windows(r, s, mu, sd) for r, _ in libraries]
        dl = [np.array([p["delta"] for p in c]) for _, c in libraries]
        looks = {"full": nearest(np.vstack(zl), np.concatenate(dl), z), "without_offsets": nearest(np.vstack(zl[:2]), np.concatenate(dl[:2]), z)}
        out[str(s)] = {name: {sub: scored(pred[healthy + ids], delta[healthy + ids], [per[i] for i in healthy + ids]) for sub, ids in subsets.items()}
                       for name, pred in looks.items()}
        out[str(s)]["full"]["single_found_by_kind"] = {k: round(float(np.mean([above(looks["full"][i], 0.05) for i in subsets["single"]
                                                                                if kind[i] == k and per[i]["silent"] and per[i]["dangerous"]])), 4)
                                                      for k in ("strength", "friction", "offset")}
    at = out["32"]["full"]
    return out | {"mx1": passes(at["single"]), "mx2": passes(at["double"])}


def run(workers: int) -> None:
    result = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        conds = conditions(robot, torque)
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c == 0 or cond["joint"] is not None, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"mixed-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = analysed(robot, conds, rows)
        write_json(OUT, result)
        print(robot, result[robot]["masking"], result[robot]["32"]["full"], result[robot]["mx1"], result[robot]["mx2"], flush=True)
    write_json(OUT, result | {"verdicts": {"mx1": all(r["mx1"] for r in result.values()), "mx2": all(r["mx2"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
