"""Stage X: the H1's per-push choice learned again by Stage N2's method, but practising with the torque limits and 20 ms delay it
failed under in Stage S, and switching from the default only on clear evidence (Stage V's gate). Protocol in report/notes.md.

    python -m robot.delay_choice --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import limited
from robot.gate import DEFAULT, choose_margin, gated
from robot.limits import STAGES
from robot.paths import DATA, RESULTS
from robot.realistic_search import PRACTICE_FORCES, TEST_STRENGTH
from robot.selector import MODELS, arrays, case, cross_validated, ensemble, menu
from robot.stats import compare

ROOT, OUT, TRIALS = DATA / "delay_choice", RESULTS / "delay-choice.json", RESULTS / "delay-choice-trials.json.gz"
PRACTICE_SEED, PRACTICE_N, TEST_SEED, TEST_N, CHUNK = 888_000, 8000, 896_000, 2048, 50


def pushes(cohort: str) -> list[tuple[int, float]]:
    if cohort == "test":
        return [(s, TEST_STRENGTH["h1"]) for s in range(TEST_SEED, TEST_SEED + TEST_N)]
    forces = np.random.default_rng([PRACTICE_SEED, 3]).uniform(*PRACTICE_FORCES["h1"], PRACTICE_N)
    return [(PRACTICE_SEED + i, float(f)) for i, f in enumerate(forces)]


def record(task: tuple[str, int]) -> list[dict[str, Any]]:
    cohort, start = task
    walker, levers, gyro = limited(STAGES["s"].lag), menu("h1"), read_json(STAGES["s"].out)["calibration"]["gyro"]
    todo = pushes(cohort)[start : start + CHUNK]
    return Checkpoint(ROOT / f"{cohort}-{start}.json", {"gyro": gyro, "cases": todo}).collect("rows", todo, lambda c: case(walker, gyro, levers, *c))


def tables(practice: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(menu("h1"))
    x, y = arrays(practice, names)
    cv = {model: cross_validated(x, y, model) for model in MODELS}
    model = min(cv, key=lambda m: (cv[m], list(MODELS).index(m)))
    chosen = choose_margin(x, y, model)
    alarmed = [r for r in test if r["alarm"] is not None]
    p = ensemble(x, y, model)(np.array([r["x"] for r in alarmed], np.float32))
    picks = {"ungated": p.argmin(1), "gated": gated(p, chosen["margin"])}
    fell = {n: np.array([r["falls"][n] is not None for r in alarmed]) for n in names}
    fell |= {k: np.array([r["falls"][names[i]] is not None for r, i in zip(alarmed, v, strict=True)]) for k, v in picks.items()}
    rng = np.random.default_rng(0)
    test_result = {k: compare(fell[k], fell[DEFAULT], rng) for k in picks}
    return {
        "practice": {"pushes": len(practice), "alarmed": len(x), "falls": dict(zip(names, map(int, y.sum(0)), strict=True)), "cross_validated_falls": cv, "model": model, "margin": chosen},
        "test": {
            "pushes": len(test),
            "alarmed": len(alarmed),
            "falls": {k: int(f.sum()) for k, f in fell.items()},
            "hindsight_falls": int(np.all([fell[n] for n in names], axis=0).sum()),
            "switched": {k: int((v != names.index(DEFAULT)).sum()) for k, v in picks.items()},
            "vs_default": test_result,
        },
        "success": test_result["gated"]["difference_in_fall_rate"] < 0 and test_result["gated"]["mcnemar_p"] < 0.05,
    }


def run(workers: int) -> None:
    tasks = [(cohort, start) for cohort, n in (("practice", PRACTICE_N), ("test", TEST_N)) for start in range(0, n, CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        chunks = list(pool.map(record, tasks))
    rows: dict[str, list[dict[str, Any]]] = {"practice": [], "test": []}
    for (cohort, _), chunk in zip(tasks, chunks, strict=True):
        rows[cohort] += chunk
    TRIALS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    result = tables(rows["practice"], rows["test"])
    write_json(OUT, result)
    print(result["test"]["falls"], result["test"]["vs_default"]["gated"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
