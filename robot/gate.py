"""Stage V: Stage N2's per-push choice, switching from the default response only when it predicts a clearly lower chance of a
fall. Protocol in report/notes.md. The margin is chosen on Stage N2's practice pushes alone; the test is fresh.

    python -m robot.gate --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import realistic_walker
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import arrays, case, ensemble, menu
from robot.stats import compare

OUT, TRIALS = RESULTS / "gate.json", RESULTS / "gate-trials.json.gz"
TEST_SEED, TEST_N, CHUNK = 882_200, 2048, 50
DEFAULT, MARGINS = "realistic_0", np.round(np.arange(0, 0.305, 0.01), 2)
ALPHA = 0.05 / 2


def practice() -> tuple[np.ndarray, np.ndarray, str]:
    rows = json.loads(gzip.decompress((RESULTS / "selector-n2-trials.json.gz").read_bytes()))["h1"]["practice"]
    return *arrays(rows, list(menu("h1"))), read_json(RESULTS / "selector-n2.json")["h1"]["practice"]["model"]


def gated(p: np.ndarray, margin: float) -> np.ndarray:
    """Each push's response index: the lowest predicted fall chance if it beats the default's by more than the margin, else the default."""
    default, best = list(menu("h1")).index(DEFAULT), p.argmin(1)
    return np.where(p[:, default] - p[np.arange(len(p)), best] > margin, best, default)


def choose_margin(x: np.ndarray, y: np.ndarray, model: str) -> dict[str, Any]:
    """Five-fold cross-validation on practice; the margin with the fewest falls plus caused falls (a caused fall counts twice)."""
    order, p = np.random.default_rng(0).permutation(len(x)), np.zeros_like(y)
    for part in np.array_split(order, 5):
        p[part] = ensemble(x[np.setdiff1d(order, part)], y[np.setdiff1d(order, part)], model)(x[part])
    default, rows = y[:, list(menu("h1")).index(DEFAULT)], {}
    for m in MARGINS:
        fell = y[np.arange(len(y)), gated(p, m)]
        rows[float(m)] = {"falls": int(fell.sum()), "caused": int(((fell == 1) & (default == 0)).sum())}
    best = min(rows, key=lambda m: (rows[m]["falls"] + rows[m]["caused"], m))
    return {"margin": best, "cross_validated": rows}


def record(start: int) -> list[dict[str, Any]]:
    walker, gyro = realistic_walker("h1")
    levers = menu("h1")
    todo = list(range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N)))
    return Checkpoint(DATA / "gate" / f"test-{start}.json", {"gyro": gyro, "seeds": todo}).collect("rows", todo, lambda s: case(walker, gyro, levers, s, TEST_STRENGTH["h1"]))


def tables(rows: list[dict[str, Any]], chosen: dict[str, Any]) -> dict[str, Any]:
    names = list(menu("h1"))
    x, y, model = practice()
    predict = ensemble(x, y, model)
    alarmed = [r for r in rows if r["alarm"] is not None]
    p = predict(np.array([r["x"] for r in alarmed], np.float32))
    picks = {"ungated": p.argmin(1), "gated": gated(p, chosen["margin"])}
    fell = {DEFAULT: np.array([r["falls"][DEFAULT] is not None for r in alarmed])}
    fell |= {k: np.array([r["falls"][names[i]] is not None for r, i in zip(alarmed, v, strict=True)]) for k, v in picks.items()}
    caused = {k: fell[k] & ~fell[DEFAULT] for k in picks}
    rng = np.random.default_rng(0)
    harm, benefit = compare(caused["gated"], caused["ungated"], rng), compare(fell["gated"], fell[DEFAULT], rng)
    return {
        "margin": chosen,
        "pushes": len(rows),
        "alarmed": len(alarmed),
        "falls_before_alarm": sum(r["falls"][DEFAULT] is not None for r in rows if r["alarm"] is None),
        "falls": {k: int(f.sum()) for k, f in fell.items()},
        "caused": {k: int(c.sum()) for k, c in caused.items()},
        "prevented": {k: int((~fell[k] & fell[DEFAULT]).sum()) for k in picks},
        "switched": {k: int((v != names.index(DEFAULT)).sum()) for k, v in picks.items()},
        "gated_vs_ungated_caused": harm,
        "gated_vs_default": benefit,
        "gated_vs_ungated": compare(fell["gated"], fell["ungated"], rng),
        "verdicts": {
            "fewer_caused": harm["difference_in_fall_rate"] < 0 and harm["mcnemar_p"] < ALPHA,
            "still_helps": benefit["difference_in_fall_rate"] < 0 and benefit["mcnemar_p"] < ALPHA,
        },
    }


def run(workers: int) -> None:
    chosen = choose_margin(*practice())
    print("margin", chosen["margin"], flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for chunk in pool.map(record, range(0, TEST_N, CHUNK)) for r in chunk]
    TRIALS.write_bytes(gzip.compress(json.dumps({"rows": rows}).encode(), mtime=0))
    result = tables(rows, chosen)
    write_json(OUT, result)
    print(result["falls"], result["caused"], result["verdicts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
