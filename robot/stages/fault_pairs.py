"""Stage MP: synthetic double faults, each the sum of two simulated single faults' readings with their dangers summed, added to the
library of Stages ST, ST-F, CO and MX; tested on fresh single and double faults. Protocol in report/notes.md.

    python -m robot.stages.fault_pairs --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages import calibration as co
from robot.stages import fresh_faults as ff
from robot.stages import mixed_faults as mx
from robot.stages.fault_library import SECONDS, first_windows, nearest, scale, scored

OUT = RESULTS / "fault-pairs.json"
BASE = {"h1": 5_100_000, "g1": 5_400_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition
SINGLE, PAIRS = 72, 10_000                        # then 144 double faults; pairs drawn before same-joint ones are dropped


def library(robot: str, seconds: int, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Readings, Δ and faults of every recorded condition of Stages ST, ST-F, CO and MX that has a window."""
    z, delta, conds = [], [], []
    for name, out in ((robot, st.OUT), (f"fresh-{robot}", ff.OUT), (f"calibration-{robot}", co.OUT), (f"mixed-{robot}", mx.OUT)):
        saved = read_json(st.ROOT / f"{name}.json")
        z.append(first_windows(saved["rows"]["rows"], seconds, mu, sd))
        delta += [p["delta"] for p in read_json(out)[robot]["conditions"]]
        conds += saved["plan"]["conditions"]
    z_all, d_all = np.vstack(z), np.array(delta)
    ok = ~np.any(np.isnan(z_all), axis=1)
    return z_all[ok], d_all[ok], [c for c, k in zip(conds, ok, strict=True) if k]


def paired(z: np.ndarray, delta: np.ndarray, conds: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """The library with PAIRS synthetic double faults: two single faults in different joints, their readings' departures from the
    healthy mean added, their Δ added."""
    healthy = np.array([c["joint"] is None for c in conds])
    single = np.flatnonzero(~healthy & np.array([c["kind"] != "double" for c in conds]))
    joint = np.array([conds[i]["joint"] for i in single])
    rng = np.random.default_rng(0)
    a, b = rng.choice(len(single), PAIRS), rng.choice(len(single), PAIRS)
    keep = joint[a] != joint[b]
    a, b = single[a[keep]], single[b[keep]]
    return np.vstack([z, z[a] + z[b] - z[healthy].mean(0)]), np.r_[delta, delta[a] + delta[b]]


def analysed(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    per = st.judged(read_json(st.OUT)[robot]["joints"], conds, rows)
    delta, kind = np.array([p["delta"] for p in per]), [c["kind"] for c in conds]
    healthy = [i for i, k in enumerate(kind) if k == "healthy"]
    subsets = {"single": [i for i, k in enumerate(kind) if k not in ("healthy", "double")], "double": [i for i, k in enumerate(kind) if k == "double"]}
    mu, sd, _ = scale(read_json(st.ROOT / f"{robot}-reference.json")["rows"]["rows"])
    out: dict[str, Any] = {"conditions": per, "masking": {name: mx.masked([per[i] for i in ids]) for name, ids in subsets.items()}}
    for s in SECONDS:
        z = first_windows(rows, s, mu, sd)
        lib = library(robot, s, mu, sd)
        looks = {"pairs": nearest(*paired(*lib), z), "recorded": nearest(lib[0], lib[1], z)}
        out[str(s)] = {name: {sub: scored(pred[healthy + ids], delta[healthy + ids], [per[i] for i in healthy + ids]) for sub, ids in subsets.items()}
                       for name, pred in looks.items()}
    at = out["32"]["pairs"]
    return out | {"mp1": mx.passes(at["double"]), "mp2": mx.passes(at["single"])}


def run(workers: int) -> None:
    result = {}
    for robot in ("h1", "g1"):
        conds = mx.conditions(robot, read_json(st.ROOT / f"{robot}.json")["plan"]["torque"], BASE[robot], SINGLE)
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c == 0 or cond["joint"] is not None, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"pairs-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = analysed(robot, conds, rows)
        write_json(OUT, result)
        print(robot, result[robot]["masking"], result[robot]["32"]["pairs"], result[robot]["mp1"], result[robot]["mp2"], flush=True)
    write_json(OUT, result | {"verdicts": {"mp1": all(r["mp1"] for r in result.values()), "mp2": all(r["mp2"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
