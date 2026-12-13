"""Stage SF: joint moves for a slippery floor. Stage P's recipe on the G1, practising on a floor of friction 0.35, where no
six-knob recovery helps. Protocol in report/notes.md.

    python -m robot.slip_moves --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np

from robot.alarm import threshold_matching
from robot.checkpoint import Checkpoint, write_json
from robot.core import quiet_walk, realistic_walker
from robot.new_moves import BASE, alarm, network, recover, train, unpack
from robot.notice import FLOORS
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.stats import compare
from robot.walker import Walker

OUT, TRIALS = RESULTS / "slip-moves.json", RESULTS / "slip-moves-trials.json.gz"
FLOOR = FLOORS[1]
PRACTICE_SEED, TEST_SEED, TEST_N, CHUNK = 920_000, 922_000, 1024, 32
CALIBRATION = range(921_100, 921_160)


def slippery(gyro: float = np.inf) -> tuple[Walker, float]:
    """The realistic G1 on the slippery floor, and the gyro threshold given."""
    walker, _ = realistic_walker("g1")
    walker.friction = FLOOR
    return walker, gyro


def calibrate() -> dict[str, Any]:
    """The sensor study's gyro rule (3 of 60 quiet walks over the threshold), on the slippery floor."""
    walker, _ = slippery()
    _, peaks, fell, _ = zip(*(quiet_walk(walker, seed) for seed in CALIBRATION), strict=True)
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "quiet_falls": sum(fell)}


def record(task: tuple[int, float, list[float]]) -> list[dict[str, Any]]:
    start, gyro, theta = task
    walker, _ = slippery(gyro)
    base, moves = menu("g1")[BASE["g1"]], network(unpack(np.array(theta), "g1"), walker)
    todo = list(range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        at = alarm(walker, gyro, seed, TEST_STRENGTH["g1"])
        return {"seed": seed, "alarm": None} if at is None else {"seed": seed, "alarm": at.row, "knob": recover(at, base, None)[0], "moves": recover(at, base, moves)[0]}

    return Checkpoint(DATA / "slip_moves" / f"test-{start}.json", {"gyro": gyro, "seeds": todo}).collect("rows", todo, one)


def tables(rows: list[dict[str, Any]], calibration: dict[str, Any]) -> dict[str, Any]:
    alarmed = [r for r in rows if r["alarm"] is not None]
    knob, moves = (np.array([r[k] for r in alarmed]) for k in ("knob", "moves"))
    test = compare(moves, knob, np.random.default_rng(0))
    return {
        "calibration": calibration,
        "pushes": len(rows),
        "alarmed": len(alarmed),
        "falls": {"knob": int(knob.sum()), "moves": int(moves.sum())},
        "moves_vs_knob": test,
        "success": test["difference_in_fall_rate"] < 0 and test["mcnemar_p"] < 0.05,
    }


def run(workers: int) -> None:
    with ProcessPoolExecutor(1) as pool:
        calibration = pool.submit(calibrate).result()
    print(calibration, flush=True)
    trained = train("g1", workers, PRACTICE_SEED, partial(slippery, calibration["gyro"]))
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for chunk in pool.map(record, [(s, calibration["gyro"], trained["theta"]) for s in range(0, TEST_N, CHUNK)]) for r in chunk]
    TRIALS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    result = {"training": {k: v for k, v in trained.items() if k != "theta"}, "theta": trained["theta"]} | tables(rows, calibration)
    write_json(OUT, result)
    print(result["falls"], result["moves_vs_knob"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
