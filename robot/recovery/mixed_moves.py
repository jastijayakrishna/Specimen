"""Stage Y: one network of joint moves for both settings. Stage P's recipe, practising half its pushes with the torque limits alone
(Stage R's setting) and half with the 20 ms delay as well (Stage S's). Protocol in report/notes.md.

    python -m robot.recovery.mixed_moves --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import TEST_STRENGTH, arms, limited, network
from robot.paths import DATA, RESULTS
from robot.recovery.delay_moves import OUT as STAGE_U
from robot.recovery.delay_moves import compared
from robot.recovery.limits import STAGES
from robot.recovery.new_moves import OUT as STAGE_P
from robot.recovery.new_moves import train, unpack
from robot.recovery.selector import menu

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
    progress = Checkpoint(DATA / "mixed_moves" / f"{test}-{start}.json", {"gyro": gyro, "seeds": todo})
    return progress.collect("rows", todo, lambda seed: arms(walker, gyro, seed, TEST_STRENGTH["h1"], base, moves))


def tables(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = compared(rows, ARMS)
    return out | {"success": all(out[t]["stage_y_vs_knob"]["difference_in_fall_rate"] < 0 and out[t]["stage_y_vs_knob"]["mcnemar_p"] < ALPHA for t in TESTS)}


def run(workers: int) -> None:
    trained = train("h1", workers, PRACTICE_SEED, [setting("no_delay"), setting("delay")])
    thetas = {"stage_p": read_json(STAGE_P)["h1"]["theta"], "stage_u": read_json(STAGE_U)["theta"], "stage_y": trained["theta"]}
    tasks = [(test, start, thetas) for test in TESTS for start in range(0, TEST_N, CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        chunks = list(pool.map(record, tasks))
    rows = {test: [r for (t, *_), chunk in zip(tasks, chunks, strict=True) if t == test for r in chunk] for test in TESTS}
    write_trials(TRIALS, rows)
    result = {"training": {k: v for k, v in trained.items() if k != "theta"}, "theta": trained["theta"]} | tables(rows)
    write_json(OUT, result)
    print({t: result[t]["falls"] for t in TESTS}, result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
