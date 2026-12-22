"""Stage BM: Stage BV's mass and twin conditions again, each robot with its own mass seed (in Stage BV all 24 shared one). Protocol in
report/notes.md.

    python -m robot.stages.benign_masses --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.paths import RESULTS
from robot.stages import benign as bv
from robot.stages import mixed_faults as mx

OUT = RESULTS / "benign-masses.json"
BASE = {"h1": 6_300_000, "g1": 6_600_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition


def conditions(robot: str, torque: list[float]) -> list[dict[str, Any]]:
    """24 healthy; 24 robots with every body's mass and inertia scaled by 0.9-1.1, each from its own seed; then each again with one fault."""
    rng = np.random.default_rng([BASE[robot], 1])
    healthy = {"joint": None, "kind": "healthy", "level": 1.0}
    out = [healthy] * st.HEALTHY + [healthy | {"kind": "masses", "benign": {"masses": BASE[robot] + 1_000 * i}} for i in range(bv.EACH)]
    for c in range(st.HEALTHY, len(out)):
        fault = mx.one(rng, int(rng.integers(len(torque))), torque)
        out.append({"joint": fault["joint"], "kind": "twin", "faults": [fault], "benign": out[c]["benign"], "twin_of": c})
    return out


def run(workers: int) -> None:
    result = {}
    for robot in ("h1", "g1"):
        conds = conditions(robot, read_json(st.ROOT / f"{robot}.json")["plan"]["torque"])
        plan = {"robot": robot, "base": BASE[robot], "conditions": conds, "pushes": st.PUSHES, "walks": st.WALKS}
        tasks = [(robot, c, cond, c >= st.HEALTHY or c == 0, BASE[robot]) for c, cond in enumerate(conds)]
        rows = Checkpoint(st.ROOT / f"benign-masses-{robot}.json", plan).collect_in("rows", tasks, st.record, workers)
        result[robot] = bv.analysed(robot, conds, rows)
        write_json(OUT, result)
        print(robot, result[robot]["benign"], result[robot]["twins"], result[robot]["bv1"], flush=True)
    write_json(OUT, result | {"verdicts": {"bm1": all(r["bv1"] for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
