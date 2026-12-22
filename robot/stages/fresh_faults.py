"""Stage ST-F: fresh faults on both robots, their push danger looked up in Stage ST's faults as a library of simulated faults, and
with a grid of simulated faults seen only in quiet walking. Protocol in report/notes.md.

    python -m robot.stages.fresh_faults --workers 16
"""

import argparse
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages.fault_library import fault, first_windows, nearest, scale, scored, signatures

OUT = RESULTS / "fresh-faults.json"
BASE = {"h1": 2_800_000, "g1": 3_300_000}         # fresh faults: conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition
GRID_BASE = {"h1": 3_500_000, "g1": 3_700_000}    # the grid's quiet walks +100,000 + 100 per fault
STRENGTHS, FRICTIONS = np.round(np.arange(0.9, 0.25, -0.1), 2), np.round(np.arange(0.25, 2.01, 0.25), 2)
SECONDS, LINES = (32, 192), {"nearest": 0.05, "signature": 0.075, "signature_grid": 0.075}


def grid(torque: list[float]) -> list[dict[str, Any]]:
    """Every leg joint: motor strength 0.9 down to 0.3, and friction 0.25 to 2 times its mean quiet-walking torque."""
    return [{"joint": j, "kind": "strength", "level": float(v), "friction_nm": 0.0} for j in range(len(torque)) for v in STRENGTHS] + [
        {"joint": j, "kind": "friction", "level": float(v), "friction_nm": round(float(v) * torque[j], 4)} for j in range(len(torque)) for v in FRICTIONS]


def analysed(stage: dict[str, Any], library: dict[str, Any], reference: list[dict[str, Any]], grid_conds: list[dict[str, Any]], grid_rows: list[dict[str, Any]],
             conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = stage["joints"]
    per = st.judged(names, conds, rows)
    delta, delta_lib, lib_conds = np.array([p["delta"] for p in per]), np.array([p["delta"] for p in stage["conditions"]]), library["plan"]["conditions"]
    mu, sd, white = scale(reference)
    truth, damaged = [fault(c, names) for c in conds], np.array([c["joint"] is not None for c in conds])
    out: dict[str, Any] = {"conditions": per, "masking": {"dangerous": sum(p["dangerous"] for p in per), "silent_dangerous": sum(p["dangerous"] and p["silent"] for p in per)}}
    for s in SECONDS:
        z_lib, z_grid, z = (first_windows(r, s, mu, sd) for r in (library["rows"]["rows"], grid_rows, rows))
        pred, found = {"nearest": nearest(z_lib, delta_lib, z)}, {}
        pred["signature"], found["signature"] = signatures((z_lib, lib_conds), (delta_lib, lib_conds), names, z, white)
        pred["signature_grid"], found["signature_grid"] = signatures((np.r_[z_lib, z_grid], lib_conds + grid_conds), (delta_lib, lib_conds), names, z, white)
        cells: dict[str, Any] = {k: scored(v, delta, per, LINES[k]) for k, v in pred.items()}
        for k, f in found.items():
            cells[k] |= {"fault_found": round(float(np.mean([a == b for a, b, d in zip(f, truth, damaged, strict=True) if d])), 4),
                         "joint_kind_found": round(float(np.mean([a.split(" ")[0].removeprefix("left_").removeprefix("right_") + a.split(" ")[-1] ==
                                                                  b.split(" ")[0].removeprefix("left_").removeprefix("right_") + b.split(" ")[-1]
                                                                  for a, b, d in zip(f, truth, damaged, strict=True) if d])), 4)}
        silent = np.flatnonzero(np.array([p["silent"] for p in per]) & ~np.isnan(pred["nearest"]))
        rng = np.random.default_rng(0)
        diff = [spearmanr(pred["signature_grid"][b], delta[b]).statistic - spearmanr(pred["nearest"][b], delta[b]).statistic  # type: ignore[attr-defined]
                for b in (rng.choice(silent, len(silent)) for _ in range(500))]
        out[str(s)] = cells | {"signature_grid_minus_nearest_rho_ci95": np.quantile(diff, [0.025, 0.975]).round(4).tolist()}
    at = out["32"]
    passes = {k: at[k]["spearman_silent"] >= 0.5 and at[k]["ci95"][0] > 0.3 and at[k]["silent_dangerous_found"] >= 0.8 and at[k]["healthy_flagged"] <= 0.10 for k in LINES}
    return out | {"passes": passes}


def run(workers: int) -> None:
    stage, result = read_json(st.OUT), {}
    for robot in ("h1", "g1"):
        library, reference = read_json(st.ROOT / f"{robot}.json"), read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"]
        torque = library["plan"]["torque"]
        grid_conds = grid(torque)
        grid_rows = Checkpoint(st.ROOT / f"grid-{robot}.json", {"robot": robot, "base": GRID_BASE[robot], "conditions": grid_conds}).collect_in(
            "rows", [(robot, c, cond, False, GRID_BASE[robot]) for c, cond in enumerate(grid_conds)], st.record, workers)
        conds = st.conditions(robot, torque, BASE[robot])
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c == 0 or cond["joint"] is not None, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"fresh-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = analysed(stage[robot], library, reference, grid_conds, grid_rows, conds, rows)
        write_json(OUT, result)
        print(robot, {k: result[robot]["32"][k] for k in LINES}, result[robot]["passes"], flush=True)
    write_json(OUT, result | {"verdicts": {"f1_nearest": all(r["passes"]["nearest"] for r in result.values()),
                                           "f2_signature_grid": all(r["passes"]["signature_grid"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
