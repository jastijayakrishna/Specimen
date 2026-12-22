"""Stage O4: the noticing learner given the slippery floor's joint moves. Stage O3's menu plus, after each gain correction, the knob
response with Stage SF's learned moves. Protocol in report/notes.md.

Practice reuses Stages O2 and O3's 6,000 episodes, which replay exactly from their seeds, so only the new actions are simulated there.

    python -m robot.recovery.notice_moves --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, read_trials, write_json, write_trials
from robot.core import TEST_STRENGTH, network
from robot.paths import DATA, RESULTS
from robot.recovery.knee import ACTIONS, MENU, STAGE_O2, tables
from robot.recovery.knee import TRIALS as STAGE_O3
from robot.recovery.new_moves import unpack
from robot.recovery.notice import Body, cases, episode
from robot.recovery.slip_moves import OUT as STAGE_SF

ROOT, OUT, TRIALS = DATA / "notice_moves", RESULTS / "notice-moves.json", RESULTS / "notice-moves-trials.json.gz"
MENUS = {"o3": ACTIONS["o3"], "o4": ACTIONS["o3"] + [f"{c}+moves" for c in MENU]}
TEST_SEED, TEST_N, CHUNK = 960_000, 2400, 50


@cache
def body() -> tuple[Body, Any]:
    b = Body()
    return b, network(unpack(np.array(read_json(STAGE_SF)["theta"]), "g1"), b.walker)


def record(task: tuple[str, int, dict[str, float]]) -> list[dict[str, Any]]:
    cohort, start, thresholds = task
    b, moves = body()
    todo = (cases("practice") + cases("practice2"))[start : start + CHUNK] if cohort == "practice" else [(s, TEST_STRENGTH["g1"]) for s in range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N))]

    def one(case: tuple[int, float]) -> dict[str, Any]:
        new = episode(b, thresholds, *case, MENU, moves)
        return new if cohort == "practice" else new | {"falls": episode(b, thresholds, *case, MENU)["falls"] | new["falls"]}

    return Checkpoint(ROOT / f"{cohort}-{start}.json", {"thresholds": thresholds, "cases": todo}).collect("rows", todo, one)


def run(workers: int) -> None:
    o2, o3 = (read_trials(p) for p in (STAGE_O2, STAGE_O3))
    thresholds = {k: v["gyro"] for k, v in o2["calibration"].items()} | {k: v["gyro"] for k, v in o3["calibration"].items()}
    tasks = [(c, s, thresholds) for c, n in (("practice", len(o2["practice"])), ("test", TEST_N)) for s in range(0, n, CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        chunks = list(pool.map(record, tasks))
    added = [r for (c, *_), chunk in zip(tasks, chunks, strict=True) if c == "practice" for r in chunk]
    test = [r for (c, *_), chunk in zip(tasks, chunks, strict=True) if c == "test" for r in chunk]
    practice = []
    for old, knee, more in zip(o2["practice"], o3["added"], added, strict=True):
        assert (old["seed"], old["x"]) == (knee["seed"], knee["x"]) == (more["seed"], more["x"]), "Stage O2 practice did not replay exactly"
        practice.append(old | {"falls": old["falls"] | knee["falls"] | more["falls"]})
    write_trials(TRIALS, {"added": added, "test": test})
    result = tables(practice, test, MENUS, count_picks=True)
    write_json(OUT, result)
    print(result["test"]["falls"], result["test"]["o4_vs_o3"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
