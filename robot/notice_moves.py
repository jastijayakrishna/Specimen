"""Stage O4: the noticing learner given the slippery floor's joint moves. Stage O3's menu plus, after each gain correction, the knob
response with Stage SF's learned moves. Protocol in report/notes.md.

Practice reuses Stages O2 and O3's 6,000 episodes, which replay exactly from their seeds, so only the new actions are simulated there.

    python -m robot.notice_moves --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.knee import ACTIONS, MENU, STAGE_O2, learner
from robot.knee import TRIALS as STAGE_O3
from robot.new_moves import network, unpack
from robot.notice import Body, cases, episode, label
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.slip_moves import OUT as STAGE_SF
from robot.stats import compare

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


def tables(practice: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    fell, about = {}, {}
    for menu, actions in MENUS.items():
        choose, about[menu] = learner(practice, actions)
        picks = [actions[int(choose(np.array([r["x"]], np.float32))[0])] if r["x"] is not None else about[menu]["best_single"] for r in test]
        fell[menu] = np.array([r["falls"][p] is not None for r, p in zip(test, picks, strict=True)])
        about[menu]["test_picks"] = {a: picks.count(a) for a in sorted(set(picks))}
    test_result = compare(fell["o4"], fell["o3"], np.random.default_rng(0))
    by = {c: [i for i, r in enumerate(test) if label(r["truth"]) == c] for c in sorted({label(r["truth"]) for r in test})}
    return {
        "practice": about,
        "test": {
            "episodes": len(test),
            "falls": {k: int(v.sum()) for k, v in fell.items()},
            "o4_vs_o3": test_result,
            "by_condition": {c: {k: int(v[i].sum()) for k, v in fell.items()} for c, i in by.items()},
        },
        "success": test_result["difference_in_fall_rate"] < 0 and test_result["mcnemar_p"] < 0.05,
    }


def run(workers: int) -> None:
    o2, o3 = (json.loads(gzip.decompress(p.read_bytes())) for p in (STAGE_O2, STAGE_O3))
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
    TRIALS.write_bytes(gzip.compress(json.dumps({"added": added, "test": test}).encode(), mtime=0))
    result = tables(practice, test)
    write_json(OUT, result)
    print(result["test"]["falls"], result["test"]["o4_vs_o3"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
