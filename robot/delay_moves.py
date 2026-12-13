"""Stage U: Stage P's joint moves learned again by the same recipe, but practising with the torque limits and 20 ms delay they
failed under in Stage S. Protocol in report/notes.md.

    python -m robot.delay_moves --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import limited
from robot.limits import STAGES
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import alarm, network, recover, train, unpack
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.stats import compare

OUT, TRIALS = RESULTS / "delay-moves.json", RESULTS / "delay-moves-trials.json.gz"
PRACTICE_SEED, TEST_N, CHUNK = 876_100, 2048, 50
TESTS = {"delay": (STAGES["s"], 878_000), "no_delay": (STAGES["r"], 880_100)}   # each test's setting (Stage S's or R's) and first seed
ARMS = ("knob", "stage_p", "stage_u")


def gyro(test: str) -> float:
    """The test setting's threshold, as Stage S or R calibrated it on its own quiet walks."""
    return read_json(TESTS[test][0].out)["calibration"]["gyro"]


def record(task: tuple[str, int, list[float], list[float]]) -> list[dict[str, Any]]:
    test, start, stage_p, stage_u = task
    (stage, first), threshold = TESTS[test], gyro(test)
    walker, base = limited(stage.lag), menu("h1")["realistic_0"]
    moves = {"knob": None, "stage_p": network(unpack(np.array(stage_p), "h1"), walker), "stage_u": network(unpack(np.array(stage_u), "h1"), walker)}
    todo = list(range(first + start, first + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        at = alarm(walker, threshold, seed, TEST_STRENGTH["h1"])
        return {"seed": seed, "alarm": None} if at is None else {"seed": seed, "alarm": at.row} | {k: recover(at, base, m)[0] for k, m in moves.items()}

    return Checkpoint(DATA / "delay_moves" / f"{test}-{start}.json", {"gyro": threshold, "seeds": todo}).collect("rows", todo, one)


def tables(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    for test, test_rows in rows.items():
        alarmed = [r for r in test_rows if r["alarm"] is not None]
        fell = {a: np.array([r[a] for r in alarmed]) for a in ARMS}
        out[test] = {
            "pushes": len(test_rows),
            "alarmed": len(alarmed),
            "falls": {a: int(f.sum()) for a, f in fell.items()},
            "stage_u_vs_knob": compare(fell["stage_u"], fell["knob"], rng),
            "stage_u_vs_stage_p": compare(fell["stage_u"], fell["stage_p"], rng),
        }
    primary = out["delay"]["stage_u_vs_knob"]
    out["success"] = primary["difference_in_fall_rate"] < 0 and primary["mcnemar_p"] < 0.05
    return out


def run(workers: int) -> None:
    trained = train("h1", workers, PRACTICE_SEED, (STAGES["s"].lag, gyro("delay")))
    stage_p = read_json(STAGE_P)["h1"]["theta"]
    tasks = [(test, start, stage_p, trained["theta"]) for test in TESTS for start in range(0, TEST_N, CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        chunks = list(pool.map(record, tasks))
    rows = {test: [r for (t, *_), chunk in zip(tasks, chunks, strict=True) if t == test for r in chunk] for test in TESTS}
    TRIALS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    result = {"training": {k: v for k, v in trained.items() if k != "theta"}, "theta": trained["theta"]} | tables(rows)
    write_json(OUT, result)
    print({t: result[t]["falls"] for t in TESTS}, result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
