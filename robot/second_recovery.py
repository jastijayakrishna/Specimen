"""Stage Z: a second recovery for the slow falls after hand-back. Once the first recovery has let go, if the lean the robot senses
(its gravity reading) passes the level quiet walks reach, it runs the default recovery once more. Protocol in report/notes.md.

    python -m robot.second_recovery --workers 10
"""

import argparse
import gzip
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np

from robot.alarm import threshold_matching
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import HORIZON, Alarm, build_episode, realistic_walker, steps, to_alarm
from robot.gate import DEFAULT, gated, practice
from robot.gate import OUT as STAGE_V
from robot.handback import handback
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import ensemble, menu, sense
from robot.stats import compare
from robot.walker import fallen

OUT, TRIALS = RESULTS / "second-recovery.json", RESULTS / "second-recovery-trials.json.gz"
TEST_SEED, TEST_N, CHUNK = 911_000, 2048, 50
CALIBRATION = range(913_100, 913_160)
ALPHA = 0.05 / 2


def lean(row: dict[str, Any]) -> float:
    """How far the sensed gravity reading tips from upright."""
    return float(np.hypot(*row["gravity"][:2]))


def calibrate() -> dict[str, Any]:
    """The sensor study's rule on the lean: the level 3 of 60 quiet walks pass."""
    walker, _ = realistic_walker("h1")
    peaks = []
    for seed in CALIBRATION:
        run = build_episode(walker, seed, None, True)
        peaks.append(max(lean(run.step()) for _ in range(HORIZON)))
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"lean": threshold, "hits": hits}


def recover(alarm: Alarm, choice: tuple[Any, ...], default: tuple[Any, ...], level: float | None) -> int | None:
    """The fall row under the choice from the alarm (None: upright), with the default run once more if, after hand-back, the lean
    passes `level` (None: never)."""
    run = alarm.run
    run.load(alarm.state)
    walker, back = run.walker, handback(choice)
    for k, row in enumerate(steps(run, choice, alarm.felt, alarm.command, HORIZON - run.row)):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return alarm.row + 1 + k
        if level is not None and k >= back and lean(row) > level:
            for j, again in enumerate(steps(run, default, row["felt_v"].copy(), alarm.command, HORIZON - run.row)):
                if fallen(again["height"], again["tilt"], walker.fall_height):
                    return alarm.row + 2 + k + j
            return None
    return None


@cache
def chooser() -> Any:
    """Stage V's gated choice, refitted on Stage N2's practice: a function from readings to response indices."""
    x, y, model = practice()
    predict, margin = ensemble(x, y, model), read_json(STAGE_V)["margin"]["margin"]
    return lambda z: gated(predict(z), margin)


def record(task: tuple[int, float]) -> list[dict[str, Any]]:
    start, level = task
    walker, gyro = realistic_walker("h1")
    levers, choose = menu("h1"), chooser()
    names, default = list(levers), levers[DEFAULT]
    todo = list(range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        recent: deque = deque(maxlen=6)
        alarm, fall = to_alarm(build_episode(walker, seed, TEST_STRENGTH["h1"], True), gyro, see=recent.append)
        if alarm is None:
            return {"seed": seed, "alarm": None, "fall": fall}
        pick = names[int(choose(sense(recent, alarm.command, walker)[None])[0])]
        runs = {"choice": (levers[pick], None), "choice_second": (levers[pick], level), "default": (default, None), "default_second": (default, level)}
        return {"seed": seed, "alarm": alarm.row, "pick": pick} | {k: recover(alarm, c, default, lv) for k, (c, lv) in runs.items()}

    return Checkpoint(DATA / "second_recovery" / f"test-{start}.json", {"lean": level, "seeds": todo}).collect("rows", todo, one)


def tables(rows: list[dict[str, Any]], calibration: dict[str, Any]) -> dict[str, Any]:
    alarmed = [r for r in rows if r["alarm"] is not None]
    fell = {k: np.array([r[k] is not None for r in alarmed]) for k in ("choice", "choice_second", "default", "default_second")}
    rng = np.random.default_rng(0)
    tests = {k: compare(fell[f"{k}_second"], fell[k], rng) for k in ("choice", "default")}
    return {
        "calibration": calibration,
        "pushes": len(rows),
        "alarmed": len(alarmed),
        "falls": {k: int(f.sum()) for k, f in fell.items()},
        "second_vs_without": tests,
        "verdicts": {k: t["difference_in_fall_rate"] < 0 and t["mcnemar_p"] < ALPHA for k, t in tests.items()},
    }


def run(workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        calibration = pool.submit(calibrate).result()
        print(calibration, flush=True)
        rows = [r for chunk in pool.map(record, [(s, calibration["lean"]) for s in range(0, TEST_N, CHUNK)]) for r in chunk]
    TRIALS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    result = tables(rows, calibration)
    write_json(OUT, result)
    print(result["falls"], result["verdicts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
