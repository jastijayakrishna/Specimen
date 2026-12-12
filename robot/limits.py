"""Stages R and S: do the H1's learned per-push choice and learned joint moves still help when its motors have the real torque
limits (R), and also a 20 ms actuation delay (S)?

Protocols in report/notes.md. The MuJoCo model clamps no torque; here every leg actuator is clamped to the H1 URDF's effort limit and
the gyro alarm is recalibrated. Nothing is retrained: the selector is Stage N2's, trained on its practice archive, and the joint
moves are Stage P's network.

    python -m robot.limits --stage s --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from robot.alarm import threshold_matching
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import quiet_walk, realistic_walker
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import alarm, network, recover, unpack
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import case, menu, stage_n2_policy
from robot.stats import compare
from robot.walker import DECIMATION, Walker

EFFORT = np.array([200, 200, 200, 300, 40] * 2, float)  # unitree_rl_gym h1.urdf, N·m
TEST_N, CHUNK = 2048, 50
ALPHA = 0.05 / 2


class Stage(NamedTuple):
    name: str
    lag: int            # actuation delay in physics steps of 2 ms
    test_seed: int
    calibration: range

    @property
    def out(self) -> Path:
        return RESULTS / f"{self.name}.json"

    @property
    def trials(self) -> Path:
        return RESULTS / f"{self.name}-trials.json.gz"


STAGES = {"r": Stage("limits", 0, 837_000, range(839_100, 839_160)), "s": Stage("delay", DECIMATION, 870_000, range(872_100, 872_160))}


def limited(lag: int = 0) -> Walker:
    walker, _ = realistic_walker("h1")
    walker.model.actuator_forcelimited[:] = 1
    walker.model.actuator_forcerange[:] = np.stack([-EFFORT, EFFORT], 1)
    walker.lag = lag
    return walker


def calibrate(stage: Stage) -> dict[str, Any]:
    """The sensor study's gyro rule (3 of 60 quiet walks over the threshold), in the stage's setting."""
    walker = limited(stage.lag)
    _, peaks, fell, _ = zip(*(quiet_walk(walker, seed) for seed in stage.calibration), strict=True)
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "quiet_falls": sum(fell)}


def record(task: tuple[Stage, int, float, list[float]]) -> list[dict[str, Any]]:
    stage, start, gyro, theta = task
    walker, levers = limited(stage.lag), menu("h1")
    moves = network(unpack(np.array(theta), "h1"), walker)
    todo = list(range(stage.test_seed + start, stage.test_seed + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        row = case(walker, gyro, levers, seed, TEST_STRENGTH["h1"])
        at = alarm(walker, gyro, seed, TEST_STRENGTH["h1"])
        row["moves"] = None if at is None else {"knob": recover(at, levers["realistic_0"], None)[0], "learned": recover(at, levers["realistic_0"], moves)[0]}
        return row

    progress = Checkpoint(DATA / stage.name / f"test-{start}.json", {"gyro": gyro, "seeds": todo})
    return progress.collect("rows", todo, one)


def tables(rows: list[dict[str, Any]], calibration: dict[str, Any]) -> dict[str, Any]:
    names = list(menu("h1"))
    choose = stage_n2_policy()
    fell = {n: np.array([r["falls"][n] is not None for r in rows]) for n in names}
    picks = [names[int(choose(np.array([r["x"]], np.float32))[0])] if r["alarm"] is not None else "realistic_0" for r in rows]
    fell["selector"] = np.array([r["falls"][p] is not None for r, p in zip(rows, picks, strict=True)])
    moved = [r for r in rows if r["moves"] is not None]
    knob, learned = (np.array([r["moves"][k] for r in moved]) for k in ("knob", "learned"))
    rng = np.random.default_rng(0)
    selector, moves = compare(fell["selector"], fell["realistic_0"], rng), compare(learned, knob, rng)
    return {
        "calibration": calibration,
        "pushes": len(rows),
        "alarmed": sum(r["alarm"] is not None for r in rows),
        "falls": {n: int(f.sum()) for n, f in fell.items()},
        "picks": {n: picks.count(n) for n in names if n in picks},
        "selector_vs_best_single": selector,
        "moves": {"pushes": len(moved), "falls": {"knob": int(knob.sum()), "learned": int(learned.sum())}, "learned_vs_knob": moves},
        "knob_rows_agree": all(r["moves"]["knob"] == (r["falls"]["realistic_0"] is not None) for r in moved),
        "verdicts": {
            "selector": selector["difference_in_fall_rate"] < 0 and selector["mcnemar_p"] < ALPHA,
            "moves": moves["difference_in_fall_rate"] < 0 and moves["mcnemar_p"] < ALPHA,
        },
    }


def run(stage: Stage, workers: int) -> None:
    theta = read_json(STAGE_P)["h1"]["theta"]
    with ProcessPoolExecutor(workers) as pool:
        calibration = pool.submit(calibrate, stage).result()
        print(calibration, flush=True)
        chunks = list(pool.map(record, [(stage, start, calibration["gyro"], theta) for start in range(0, TEST_N, CHUNK)]))
    rows = [r for chunk in chunks for r in chunk]
    stage.trials.write_bytes(gzip.compress(json.dumps({"calibration": calibration, "rows": rows}).encode(), mtime=0))
    result = tables(rows, calibration)
    write_json(stage.out, result)
    print(result["falls"], result["moves"]["falls"], result["verdicts"], result["knob_rows_agree"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="r")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(STAGES[args.stage], args.workers)
