"""Stage Y: one network of joint moves for both settings. Stage P's recipe, practising half its pushes with the torque limits alone
(Stage R's setting) and half with the 20 ms delay as well (Stage S's). Protocol in report/notes.md.

    python -m robot.mixed_moves --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import limited
from robot.delay_moves import OUT as STAGE_U
from robot.limits import STAGES
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import alarm, network, recover, train, unpack
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.stats import compare

OUT, TRIALS = RESULTS / "mixed-moves.json", RESULTS / "mixed-moves-trials.json.gz"
PRACTICE_SEED, TEST_N, CHUNK = 904_000, 2048, 50
TESTS = {"delay": (STAGES["s"], 905_000), "no_delay": (STAGES["r"], 907_100)}
ARMS = ("knob", "stage_p", "stage_u", "stage_y")
ALPHA = 0.05 / 2


def setting(test: str) -> tuple[int, float]:
    """The test's (delay, gyro threshold), as Stage S or R calibrated it on its own quiet walks."""
    stage = TESTS[test][0]
    return stage.lag, read_json(stage.out)["calibration"]["gyro"]


def record(task: tuple[str, int, dict[str, list[float]]]) -> list[dict[str, Any]]:
    test, start, thetas = task
    (lag, gyro), first = setting(test), TESTS[test][1]
    walker, base = limited(lag), menu("h1")["realistic_0"]
    moves = {"knob": None} | {k: network(unpack(np.array(t), "h1"), walker) for k, t in thetas.items()}
    todo = list(range(first + start, first + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        at = alarm(walker, gyro, seed, TEST_STRENGTH["h1"])
        return {"seed": seed, "alarm": None} if at is None else {"seed": seed, "alarm": at.row} | {k: recover(at, base, m)[0] for k, m in moves.items()}

    return Checkpoint(DATA / "mixed_moves" / f"{test}-{start}.json", {"gyro": gyro, "seeds": todo}).collect("rows", todo, one)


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
            **{f"stage_y_vs_{a}": compare(fell["stage_y"], fell[a], rng) for a in ARMS[:3]},
        }
    out["success"] = all(out[t]["stage_y_vs_knob"]["difference_in_fall_rate"] < 0 and out[t]["stage_y_vs_knob"]["mcnemar_p"] < ALPHA for t in TESTS)
    return out


def run(workers: int) -> None:
    trained = train("h1", workers, PRACTICE_SEED, [setting("no_delay"), setting("delay")])
    thetas = {"stage_p": read_json(STAGE_P)["h1"]["theta"], "stage_u": read_json(STAGE_U)["theta"], "stage_y": trained["theta"]}
    tasks = [(test, start, thetas) for test in TESTS for start in range(0, TEST_N, CHUNK)]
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
