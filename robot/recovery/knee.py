"""Stage O3: the noticing learner given a remedy for a weak knee under load. Stage O2's menu plus two corrections that raise every
gain 1.5x and make up one knee's lost gain (x1.6 more). Protocol in report/notes.md.

Practice reuses Stage O2's 6,000 episodes, which replay exactly from their seeds, so only the new corrections are simulated there.

    python -m robot.recovery.knee --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_trials, write_json, write_trials
from robot.core import TEST_STRENGTH
from robot.paths import DATA, RESULTS
from robot.recovery.notice import CORRECTIONS, LEFT_KNEE, RESPONSES, RIGHT_KNEE, Body, calibrated, cases, episode, label
from robot.recovery.selector import MODELS, cross_validated, policy
from robot.stats import compare

ROOT, OUT, TRIALS, STAGE_O2 = DATA / "knee", RESULTS / "knee.json", RESULTS / "knee-trials.json.gz", RESULTS / "notice-o2-trials.json.gz"
NEW = {"all_1.5+left_knee": {"all": 1.5, LEFT_KNEE: 2.4}, "all_1.5+right_knee": {"all": 1.5, RIGHT_KNEE: 2.4}}
MENU = CORRECTIONS | NEW
ACTIONS = {"o2": [f"{c}+{r}" for c in CORRECTIONS for r in RESPONSES], "o3": [f"{c}+{r}" for c in MENU for r in RESPONSES]}
TEST_SEED, TEST_N, CHUNK = 914_000, 2400, 50


def record(task: tuple[str, int, dict[str, float]]) -> list[dict[str, Any]]:
    cohort, start, thresholds = task
    body, menu = Body(), NEW if cohort == "practice" else MENU
    todo = (cases("practice") + cases("practice2"))[start : start + CHUNK] if cohort == "practice" else [(s, TEST_STRENGTH["g1"]) for s in range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N))]
    return Checkpoint(ROOT / f"{cohort}-{start}.json", {"thresholds": thresholds, "cases": todo}).collect("rows", todo, lambda c: episode(body, thresholds, c[0], c[1], menu))


def learner(practice: list[dict[str, Any]], actions: list[str]) -> tuple[Any, dict[str, Any]]:
    """Stage O's method on these actions: the model chosen by cross-validated falls, refitted on all practice."""
    read = [r for r in practice if r["x"] is not None]
    x = np.array([r["x"] for r in read], np.float32)
    y = np.array([[r["falls"][a] is not None for a in actions] for r in read], np.float32)
    cv = {m: cross_validated(x, y, m) for m in ("single", *MODELS)}
    chosen = min(cv, key=lambda m: (cv[m], ["single", *MODELS].index(m)))
    return policy(x, y, chosen), {"cross_validated_falls": cv, "model": chosen, "best_single": actions[int(np.argmin(y.sum(0)))]}


def tables(practice: list[dict[str, Any]], test: list[dict[str, Any]], menus: dict[str, list[str]] = ACTIONS, count_picks: bool = False) -> dict[str, Any]:
    """The learner fitted on each menu's practice, then its falls on the test: the second menu against the first, overall and per
    hidden condition. count_picks: also how often each action was picked in the test."""
    fell, about = {}, {}
    for menu, actions in menus.items():
        choose, about[menu] = learner(practice, actions)
        picks = [actions[int(choose(np.array([r["x"]], np.float32))[0])] if r["x"] is not None else about[menu]["best_single"] for r in test]
        fell[menu] = np.array([r["falls"][p] is not None for r, p in zip(test, picks, strict=True)])
        if count_picks:
            about[menu]["test_picks"] = {a: picks.count(a) for a in sorted(set(picks))}
    old, new = menus
    test_result = compare(fell[new], fell[old], np.random.default_rng(0))
    by = {c: [i for i, r in enumerate(test) if label(r["truth"]) == c] for c in sorted({label(r["truth"]) for r in test})}
    return {
        "practice": about,
        "test": {
            "episodes": len(test),
            "falls": {k: int(v.sum()) for k, v in fell.items()},
            f"{new}_vs_{old}": test_result,
            "by_condition": {c: {k: int(v[i].sum()) for k, v in fell.items()} for c, i in by.items()},
        },
        "success": test_result["difference_in_fall_rate"] < 0 and test_result["mcnemar_p"] < 0.05,
    }


def run(workers: int) -> None:
    o2 = read_trials(STAGE_O2)
    with ProcessPoolExecutor(workers) as pool:
        new = dict(zip(NEW, pool.map(calibrated, NEW, [MENU] * len(NEW)), strict=True))
        thresholds = {k: v["gyro"] for k, v in o2["calibration"].items()} | {k: v["gyro"] for k, v in new.items()}
        print(thresholds, flush=True)
        tasks = [(c, s, thresholds) for c, n in (("practice", len(o2["practice"])), ("test", TEST_N)) for s in range(0, n, CHUNK)]
        chunks = list(pool.map(record, tasks))
    added = [r for (c, *_), chunk in zip(tasks, chunks, strict=True) if c == "practice" for r in chunk]
    test = [r for (c, *_), chunk in zip(tasks, chunks, strict=True) if c == "test" for r in chunk]
    practice = []
    for old, more in zip(o2["practice"], added, strict=True):
        assert (old["seed"], old["x"]) == (more["seed"], more["x"]), "Stage O2 practice did not replay exactly"
        practice.append(old | {"falls": old["falls"] | more["falls"]})
    write_trials(TRIALS, {"calibration": new, "added": added, "test": test})
    result = {"calibration": {k: {"gyro": v["gyro"], "hits": v["hits"]} for k, v in new.items()}} | tables(practice, test)
    write_json(OUT, result)
    print(result["test"]["falls"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
