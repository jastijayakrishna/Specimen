"""Stage R: do the H1's learned per-push choice and learned joint moves still help when its motors have the real torque limits?

Protocol in report/notes.md. The MuJoCo model clamps no torque; here every leg actuator is clamped to the H1 URDF's effort limit and
the gyro alarm is recalibrated. Nothing is retrained: the selector is Stage N2's, trained on its practice archive, and the joint
moves are Stage P's network.

    python -m robot.limits --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.learn import compare
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import alarm, network, recover, unpack
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH, realistic_walker
from robot.selector import arrays, case, menu, policy
from robot.sensors import threshold_matching
from robot.support.score import held_score
from robot.validation import build_episode, walk_baseline
from robot.walker import Walker

ROOT, OUT = DATA / "limits", RESULTS / "limits.json"
TRIALS = RESULTS / "limits-trials.json.gz"
EFFORT = np.array([200, 200, 200, 300, 40] * 2, float)  # unitree_rl_gym h1.urdf, N·m
TEST_SEED, TEST_N, CHUNK = 837_000, 2048, 50
CALIBRATION = range(839_100, 839_160)
ALPHA = 0.05 / 2


def limited() -> Walker:
    walker, _ = realistic_walker("h1")
    walker.model.actuator_forcelimited[:] = 1
    walker.model.actuator_forcerange[:] = np.stack([-EFFORT, EFFORT], 1)
    return walker


def calibrate() -> dict[str, Any]:
    """The sensor study's gyro rule (3 of 60 quiet walks over the threshold), with the torque limits."""
    walker, peaks, falls = limited(), [], 0
    for seed in CALIBRATION:
        watch, _, fall, _ = walk_baseline(build_episode(walker, seed, None, True), np.inf, np.inf)
        falls += fall is not None
        peaks.append(float(held_score(watch.tilt).max(initial=-np.inf)))
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "quiet_falls": falls}


def record(task: tuple[int, float, list[float]]) -> list[dict[str, Any]]:
    start, gyro, theta = task
    walker, levers = limited(), menu("h1")
    moves = network(unpack(np.array(theta), "h1"), walker)
    todo = list(range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        row = case(walker, gyro, levers, seed, TEST_STRENGTH["h1"])
        at = alarm(walker, gyro, seed, TEST_STRENGTH["h1"])
        row["moves"] = None if at is None else {"knob": recover(walker, at, levers["realistic_0"], None)[0], "learned": recover(walker, at, levers["realistic_0"], moves)[0]}
        return row

    progress = Checkpoint(ROOT / f"test-{start}.json", {"gyro": gyro, "seeds": todo})
    return progress.collect("rows", todo, one)


def tables(rows: list[dict[str, Any]], calibration: dict[str, Any]) -> dict[str, Any]:
    names = list(menu("h1"))
    practice = json.loads(gzip.decompress((RESULTS / "selector-n2-trials.json.gz").read_bytes()))["h1"]["practice"]
    choose = policy(*arrays(practice, names), read_json(RESULTS / "selector-n2.json")["h1"]["practice"]["model"])
    fell = {n: np.array([r["falls"][n] is not None for r in rows]) for n in names}
    picks = [names[int(choose(np.array([r["x"]], np.float32))[0])] if r["alarm"] is not None else "realistic_0" for r in rows]
    fell["selector"] = np.array([r["falls"][p] is not None for r, p in zip(rows, picks, strict=True)])
    moved = [r for r in rows if r["moves"] is not None]
    knob, learned = (np.array([r["moves"][k] for r in moved]) for k in ("knob", "learned"))
    rng = np.random.default_rng(0)
    selector, moves = compare(fell["selector"], fell["realistic_0"], rng), compare(learned, knob, rng)
    return {
        "calibration": calibration,
        "pushes": len(rows),
        "alarmed": sum(r["alarm"] is not None for r in rows),
        "falls": {n: int(f.sum()) for n, f in fell.items()},
        "picks": {n: picks.count(n) for n in names if n in picks},
        "selector_vs_best_single": selector,
        "moves": {"pushes": len(moved), "falls": {"knob": int(knob.sum()), "learned": int(learned.sum())}, "learned_vs_knob": moves},
        "knob_rows_agree": all(r["moves"]["knob"] == (r["falls"]["realistic_0"] is not None) for r in moved),
        "verdicts": {
            "selector": selector["difference_in_fall_rate"] < 0 and selector["mcnemar_p"] < ALPHA,
            "moves": moves["difference_in_fall_rate"] < 0 and moves["mcnemar_p"] < ALPHA,
        },
    }


def run(workers: int) -> None:
    theta = read_json(STAGE_P)["h1"]["theta"]
    with ProcessPoolExecutor(workers) as pool:
        calibration = pool.submit(calibrate).result()
        print(calibration, flush=True)
        chunks = list(pool.map(record, [(start, calibration["gyro"], theta) for start in range(0, TEST_N, CHUNK)]))
    rows = [r for chunk in chunks for r in chunk]
    TRIALS.write_bytes(gzip.compress(json.dumps({"calibration": calibration, "rows": rows}).encode(), mtime=0))
    result = tables(rows, calibration)
    write_json(OUT, result)
    print(result["falls"], result["moves"]["falls"], result["verdicts"], result["knob_rows_agree"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
