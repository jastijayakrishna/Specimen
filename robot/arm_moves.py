"""Stage W: the G1 learns to balance with its arms. Protocol in report/notes.md.

The frozen walker keeps the legs. The G1's arms, welded to its torso in the model the walker was trained on, are freed (shoulder
pitch, roll and yaw and elbow per arm; at rest the body is the trained one) and held at rest. After the gyro alarm a small network
sets the arm joints' targets for 1.5 s on top of the G1's best knob response, then the arms go back to rest. It is trained by
Stage P's evolution strategies from the arms at rest.

    python -m robot.arm_moves --workers 10
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot.alarm import threshold_matching
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import HORIZON, MOVE_ROWS, SENSOR_STUDY, Alarm, quiet_walk, steps
from robot.evolve import BATCH, POPULATION, evolve, spread
from robot.new_moves import FORCES, HIDDEN, PRACTICE_N, RATE, SIGMA, VALIDATION_N, alarm, score
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.stats import compare
from robot.walker import CTRL_HZ, Walker, fallen

ROOT, OUT, TRIALS = DATA / "arm_moves", RESULTS / "arm-moves.json", RESULTS / "arm-moves-trials.json.gz"
PRACTICE_SEED, TEST_SEED, TEST_N, CHUNK = 884_300, 886_000, 1024, 32
CALIBRATION = range(885_200, 885_260)
ARM_LIMIT = 1.5         # rad from rest, each arm joint


def armed() -> Walker:
    """The realistic G1 (training noise, estimated contact) with its arms freed."""
    spec = read_json(SENSOR_STUDY)["g1"]["both"]
    walker = Walker("g1", noise=1, arms=True)
    walker.estimate_contact(spec["contact_fit"]["indices"], spec["contact_fit"]["thresholds"])
    return walker


def calibrate() -> dict[str, Any]:
    """The sensor study's gyro rule (3 of 60 quiet walks over the threshold), with the arms freed."""
    _, peaks, fell, _ = zip(*(quiet_walk(armed(), seed) for seed in CALIBRATION), strict=True)
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "quiet_falls": sum(fell)}


def shapes(walker: Walker) -> list[tuple[int, ...]]:
    inputs, outputs = 2 * walker.legs + 12, walker.model.nu - walker.legs
    return [(HIDDEN, inputs), (HIDDEN,), (outputs, HIDDEN), (outputs,)]


def unpack(theta: np.ndarray, walker: Walker) -> list[np.ndarray]:
    out, at = [], 0
    for shape in shapes(walker):
        n = int(np.prod(shape))
        out.append(theta[at : at + n].reshape(shape))
        at += n
    return out


def arm_targets(layers: list[np.ndarray], row: dict[str, Any], walker: Walker, since: int) -> np.ndarray:
    """Stage P's network and inputs (leg joints, gyro, gravity, felt velocity, time since the alarm), aimed at the arms."""
    t = since / CTRL_HZ
    s = np.concatenate([row["q"] - walker.default, 0.1 * row["qd"], row["gyro"], row["gravity"], row["felt_v"], [t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]])
    w1, b1, w2, b2 = layers
    return ARM_LIMIT * np.tanh(w2 @ np.tanh(w1 @ s + b1) + b2)


def recover(case: Alarm, base: tuple[Any, ...], layers: list[np.ndarray] | None) -> tuple[bool, float]:
    """The knob response from the alarm with the arms moved for 1.5 s, then back to rest: (fell, share of the rest of the run survived)."""
    run = case.run
    run.load(case.state)
    walker = run.walker
    for k, row in enumerate(steps(run, base, case.felt, case.command, HORIZON - run.row, observe=layers is not None)):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return True, (k + 1) / (HORIZON - case.row - 1)
        if layers is not None and k <= MOVE_ROWS:         # as Stage P's moves: rows 1 to MOVE_ROWS after the alarm, then rest
            walker.arm_target = arm_targets(layers, row, walker, k + 1) if k < MOVE_ROWS else np.zeros_like(walker.arm_target)
    return False, 1.0


state: dict[str, Any] = {}


def setup(gyro: float, seeds: list[tuple[int, float]]) -> None:
    walker = armed()
    cases = [alarm(walker, gyro, s, f) for s, f in seeds]
    state.update(walker=walker, base=menu("g1")["realistic_0"], cases=[c for c in cases if c is not None])


def evaluate(task: tuple[list[np.ndarray], list[int]]) -> list[list[float]]:
    thetas, indices = task
    w, base = state["walker"], state["base"]
    return [[score(*recover(state["cases"][i], base, unpack(theta, w))) for i in indices] for theta in thetas]


def practice_seeds() -> list[tuple[int, float]]:
    forces = np.random.default_rng([PRACTICE_SEED, 3]).uniform(*FORCES["g1"], PRACTICE_N)
    return [(PRACTICE_SEED + i, float(f)) for i, f in enumerate(forces)]


def len_cases() -> int:
    return len(state["cases"])


def train(gyro: float, workers: int) -> dict[str, Any]:
    """Stage P's evolution strategies, from the arms at rest; the best-validated mean is kept."""
    progress = Checkpoint(ROOT / "train.json", {"population": POPULATION, "batch": BATCH, "sigma": SIGMA, "rate": RATE, "gyro": gyro})
    rng, first = np.random.default_rng([PRACTICE_SEED, 7]), shapes(armed())
    theta = np.zeros(sum(int(np.prod(s)) for s in first))
    theta[: int(np.prod(first[0]))] = rng.normal(0, 1 / np.sqrt(first[0][1]), int(np.prod(first[0])))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(gyro, practice_seeds())) as pool:
        validation = list(range(VALIDATION_N))

        def scores(thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
            return spread(pool, workers, evaluate, thetas, ids)

        if not progress.rows.get("generations"):
            progress.rows["knob_validation"] = [float(scores([np.zeros_like(theta)], validation)[0].mean())]
        history = evolve(progress, "theta", theta, rng, scores, np.arange(VALIDATION_N, pool.submit(len_cases).result()), validation, SIGMA, RATE, "g1 arms")
    best = max((h for h in history if "validation" in h), key=lambda h: h["validation"])
    return {
        "knob_validation": progress.rows["knob_validation"][0],
        "best": {k: best[k] for k in ("generation", "validation")},
        "theta": best["theta"],
        "curve": [(h["generation"], h["batch_fitness"], h.get("validation")) for h in history],
    }


def record(task: tuple[int, float, list[float]]) -> list[dict[str, Any]]:
    start, gyro, theta = task
    walker, base = armed(), menu("g1")["realistic_0"]
    layers = unpack(np.array(theta), walker)
    todo = list(range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        at = alarm(walker, gyro, seed, TEST_STRENGTH["g1"])
        return {"seed": seed, "alarm": None} if at is None else {"seed": seed, "alarm": at.row, "knob": recover(at, base, None)[0], "arms": recover(at, base, layers)[0]}

    return Checkpoint(ROOT / f"test-{start}.json", {"gyro": gyro, "seeds": todo}).collect("rows", todo, one)


def tables(rows: list[dict[str, Any]], calibration: dict[str, Any]) -> dict[str, Any]:
    alarmed = [r for r in rows if r["alarm"] is not None]
    knob, arms = (np.array([r[k] for r in alarmed]) for k in ("knob", "arms"))
    test = compare(arms, knob, np.random.default_rng(0))
    return {
        "calibration": calibration,
        "pushes": len(rows),
        "alarmed": len(alarmed),
        "falls": {"knob": int(knob.sum()), "arms": int(arms.sum())},
        "arms_vs_knob": test,
        "success": test["difference_in_fall_rate"] < 0 and test["mcnemar_p"] < 0.05,
    }


def run(workers: int) -> None:
    with ProcessPoolExecutor(1) as pool:
        calibration = pool.submit(calibrate).result()
    print(calibration, flush=True)
    trained = train(calibration["gyro"], workers)
    with ProcessPoolExecutor(workers) as pool:
        chunks = list(pool.map(record, [(start, calibration["gyro"], trained["theta"]) for start in range(0, TEST_N, CHUNK)]))
    rows = [r for chunk in chunks for r in chunk]
    TRIALS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    result = {"training": {k: v for k, v in trained.items() if k != "theta"}, "theta": trained["theta"]} | tables(rows, calibration)
    write_json(OUT, result)
    print(result["falls"], result["arms_vs_knob"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
