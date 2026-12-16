"""Stage Q3: Stage P's joint moves learned on top of the PPO-retrained H1 (Stage Q2). Protocol in report/notes.md.

    python -m robot.ppo_moves --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.baselines import actor, retrain, whole
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import Walker, realistic_walker
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import alarm, network, recover, train, unpack
from robot.paths import DATA, RESULTS
from robot.ppo import OUT as STAGE_Q2
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.stats import compare

OUT = RESULTS / "ppo-moves.json"
PRACTICE_SEED, TEST_SEED, TEST_N = 1_060_000, 1_070_000, 1_024
ARMS = ("knob", "stage_p", "stage_q3")


def ppo_walker() -> tuple[Walker, float]:
    """The PPO-retrained H1 and the gyro threshold its own quiet walks gave in Stage Q2."""
    q2 = read_json(STAGE_Q2)
    walker = realistic_walker("h1")[0]
    retrain(walker, [p.detach().clone() for p in actor(walker)], np.array(q2["training"]["delta"]))
    return walker, q2["quiet_walking"]["ppo"]["gyro"]


worker: dict[str, Any] = {}


def test_case(task: tuple[int, dict[str, list[float]]]) -> dict[str, Any]:
    seed, thetas = task
    if not worker:
        walker, gyro = ppo_walker()
        worker.update(walker=walker, gyro=gyro, base=menu("h1")["realistic_0"],
                      moves={"knob": None} | {k: network(unpack(np.array(t), "h1"), walker) for k, t in thetas.items()})
    w, strength = worker["walker"], TEST_STRENGTH["h1"]
    case = alarm(w, worker["gyro"], seed, strength)
    if case is None:
        fell = whole(w, np.inf, worker["base"], seed, strength)[0]
        return {"seed": seed, "alarm": None} | {k: fell for k in ARMS}
    return {"seed": seed, "alarm": case.row} | {k: recover(case, worker["base"], m)[0] for k, m in worker["moves"].items()}


def run(workers: int) -> None:
    trained = train("h1", workers, PRACTICE_SEED, ppo_walker)
    thetas = {"stage_p": read_json(STAGE_P)["h1"]["theta"], "stage_q3": trained["theta"]}
    seeds = list(range(TEST_SEED, TEST_SEED + TEST_N))
    progress = Checkpoint(DATA / "ppo" / "moves-test.json", {"seeds": [seeds[0], len(seeds)], "theta": trained["theta"]})
    done = len(progress.rows.get("rows", []))
    with ProcessPoolExecutor(workers) as pool:
        results = iter(pool.map(test_case, [(s, thetas) for s in seeds[done:]]))
        rows = progress.collect("rows", seeds, lambda _: next(results))
    fell = {k: np.array([r[k] for r in rows]) for k in ARMS}
    against = {k: compare(fell["stage_q3"], fell[k], np.random.default_rng(0)) for k in ("knob", "stage_p")}
    c = against["knob"]
    result = {
        "training": {k: v for k, v in trained.items() if k != "theta"},
        "theta": trained["theta"],
        "test": {"pushes": len(rows), "alarmed": sum(r["alarm"] is not None for r in rows), "falls": {k: int(v.sum()) for k, v in fell.items()},
                 "stage_q3_vs": against, "rows": rows},
        "success": c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < 0.05,
    }
    write_json(OUT, result)
    print(result["test"]["falls"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
