"""Stage CO: encoder calibration offsets. Is their push danger hidden in quiet walking, and does the 32 s look-up find it? Protocol in
report/notes.md.

    python -m robot.stages.calibration --workers 16
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import binomtest

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages.fault_library import SECONDS, first_windows, looked_up, nearest, scale, scored

OUT = RESULTS / "calibration.json"
BASE = {"h1": 3_900_000, "g1": 4_200_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition
OFFSET = 0.2                                      # rad: offsets drawn uniformly on ±OFFSET


def conditions(robot: str, legs: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng([BASE[robot], 1])
    healthy = [{"joint": None, "kind": "healthy", "level": 1.0}] * st.HEALTHY
    return healthy + [{"joint": int(rng.integers(legs)), "kind": "offset", "level": round(float(rng.uniform(-OFFSET, OFFSET)), 4)} for _ in range(st.CONDITIONS - st.HEALTHY)]


def analysed(stage: dict[str, Any], library: dict[str, Any], reference: list[dict[str, Any]], conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    per = st.judged(stage["joints"], conds, rows)
    delta, delta_lib = np.array([p["delta"] for p in per]), np.array([p["delta"] for p in stage["conditions"]])
    dangerous = [p for p in per if p["dangerous"]]
    silent = sum(p["silent"] for p in dangerous)
    out: dict[str, Any] = {"conditions": per, "masking": {"dangerous": len(dangerous), "silent": silent, "share": round(silent / len(dangerous), 4) if dangerous else None,
                                                          "ci95": np.round(binomtest(silent, len(dangerous)).proportion_ci(), 4).tolist() if dangerous else None}}
    mu, sd, _ = scale(reference)
    for s in SECONDS:
        z, z_lib = first_windows(rows, s, mu, sd), first_windows(library["rows"]["rows"], s, mu, sd)
        both = np.r_[z, z_lib]
        others = ~np.eye(len(both), dtype=bool)
        out[str(s)] = {"own_library": scored(looked_up(z, delta, ~np.eye(len(z), dtype=bool)), delta, per),
                       "stage_st_library": scored(nearest(z_lib, delta_lib, z), delta, per),
                       "both_libraries": scored(looked_up(both, np.r_[delta, delta_lib], others)[: len(z)], delta, per)}
    at = out["32"]["own_library"]
    return out | {"co1": out["masking"]["ci95"] is not None and out["masking"]["ci95"][0] > 0.10,
                  "co2": at["spearman_silent"] >= 0.5 and at["ci95"][0] > 0.3 and at["silent_dangerous_found"] >= 0.8 and at["healthy_flagged"] <= 0.10}


def run(workers: int) -> None:
    stage, result = read_json(st.OUT), {}
    for robot in ("h1", "g1"):
        library, reference = read_json(st.ROOT / f"{robot}.json"), read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"]
        conds = conditions(robot, len(stage[robot]["joints"]))
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c == 0 or cond["joint"] is not None, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"calibration-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = analysed(stage[robot], library, reference, conds, rows)
        write_json(OUT, result)
        print(robot, result[robot]["masking"], result[robot]["32"]["own_library"], result[robot]["co1"], result[robot]["co2"], flush=True)
    write_json(OUT, result | {"verdicts": {"co1": all(r["co1"] for r in result.values()), "co2": all(r["co2"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
