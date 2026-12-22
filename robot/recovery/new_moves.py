"""Stage P: the robot learns new moves, joint by joint, beyond the six knobs. Protocol in report/notes.md.

On top of the best six-knob response, a small network reads the robot's sensors every control step for 1.5 s after the alarm and
adds its own offset to every leg joint's target. It starts at zero (the knob response itself) and is trained by evolution
strategies on practice pushes, scored only by whether and how long the robot stays up.

    python -m robot.recovery.new_moves
"""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import KNOBS, TEST_STRENGTH, alarm, limited, network, realistic_walker, recover, response, score
from robot.paths import DATA, RESULTS
from robot.recovery.evolve import BATCH, POPULATION, RATE, SIGMA, learn
from robot.recovery.playground import SPECS, out, realistic
from robot.recovery.selector import menu
from robot.stats import compare
from robot.walker import Walker

ROOT = DATA / "new_moves"
OUT = RESULTS / "new-moves.json"
BASE = {"g1": "realistic_0", "h1": "realistic_0", "t1": "t1_0", "pg_g1": "pg_g1_2", "bh2": "bh2_1"}
FORCES = {"g1": (1.15, 1.45), "h1": (1.0, 1.6), "t1": (0.6, 1.0), "pg_g1": (1.4, 1.8), "bh2": (0.8, 1.2)}  # practice leans hard: most milder pushes end upright anyway
PRACTICE_SEED, PRACTICE_N = {"g1": 840_000, "h1": 842_000, "t1": 1_040_000, "pg_g1": 1_140_000, "bh2": 1_340_000}, 800
TEST_SEED, TEST_N = {"g1": 846_000, "h1": 847_000, "t1": 1_050_000, "pg_g1": 1_150_000, "bh2": 1_350_000}, 512
HIDDEN = 16


def size(walker: Walker) -> tuple[int, int]:
    return 2 * walker.model.nu + 12, walker.model.nu


@cache
def shapes(robot: str) -> list[tuple[int, ...]]:
    inputs, outputs = size(made_by(robot, None)[0])
    return [(HIDDEN, inputs), (HIDDEN,), (outputs, HIDDEN), (outputs,)]


def unpack(theta: np.ndarray, robot: str) -> list[np.ndarray]:
    out, at = [], 0
    for shape in shapes(robot):
        n = int(np.prod(shape))
        out.append(theta[at : at + n].reshape(shape))
        at += n
    return out


state: dict[str, Any] = {}


Setting = tuple[int, float] | list[tuple[int, float]] | Callable[[], tuple[Walker, float]] | None


def made_by(robot: str, setting: tuple[int, float] | Callable[[], tuple[Walker, float]] | None) -> tuple[Walker, float]:
    if setting is None:
        return realistic(robot) if robot in SPECS else realistic_walker(robot)
    if callable(setting):
        return setting()
    return limited(setting[0]), setting[1]


def knob_response(robot: str) -> tuple[Any, ...]:
    """The knob response the moves are added to: a Playground walker's from its Stage T practice, else from the menu."""
    if robot in SPECS:
        knobs = read_json(out(robot))["practices"][BASE[robot]]["knobs"]
        return response([knobs[k] for k in KNOBS])
    return menu(robot)[BASE[robot]]


def strength(robot: str) -> float:
    return read_json(out(robot))["screen"]["test_strength"] if robot in SPECS else TEST_STRENGTH[robot]


def setup(robot: str, seeds: list[tuple[int, float]], setting: Setting = None) -> None:
    """A worker's practice alarm states. setting: (delay, gyro threshold) for the torque-limited H1, None for the realistic walker,
    a function that makes (walker, gyro threshold), or a list of settings that the practice pushes take in turn."""
    made = [made_by(robot, s) for s in (setting if isinstance(setting, list) else [setting])]
    cases = [alarm(made[i % len(made)][0], made[i % len(made)][1], s, f) for i, (s, f) in enumerate(seeds)]
    state.update(robot=robot, walker=made[0][0], base=knob_response(robot), cases=[c for c in cases if c is not None])


def evaluate(task: tuple[list[np.ndarray], list[int]]) -> list[list[float]]:
    """Each parameter vector's scores on the given practice cases."""
    thetas, indices = task
    w, base = state["walker"], state["base"]
    return [[score(*recover(state["cases"][i], base, network(unpack(theta, state["robot"]), w))) for i in indices] for theta in thetas]


def practice_seeds(robot: str, start: int | None = None) -> list[tuple[int, float]]:
    start = PRACTICE_SEED[robot] if start is None else start
    forces = np.random.default_rng([start, 3]).uniform(*FORCES[robot], PRACTICE_N)
    return [(start + i, float(f)) for i, f in enumerate(forces)]


def train(robot: str, workers: int, start: int | None = None, setting: Setting = None) -> dict[str, Any]:
    """Stage P's training on the robot's practice pushes. start: the first practice seed (Stage P's by default); setting: as in setup."""
    start = PRACTICE_SEED[robot] if start is None else start
    progress = Checkpoint(ROOT / f"train-{robot}{'' if start == PRACTICE_SEED[robot] else f'-{start}'}.json", {"robot": robot, "population": POPULATION, "batch": BATCH, "sigma": SIGMA, "rate": RATE})
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(robot, practice_seeds(robot, start), setting)) as pool:
        return learn(progress, np.random.default_rng([start, 7]), shapes(robot), pool, workers, evaluate, pool.submit(len_cases).result(), robot)


def len_cases() -> int:
    return len(state["cases"])


def test_case(task: tuple[str, int, list[float]]) -> dict[str, Any]:
    robot, seed, theta = task
    if state.get("robot") != robot:
        walker, gyro = made_by(robot, None)
        state.update(robot=robot, walker=walker, gyro=gyro, base=knob_response(robot))
    case = alarm(state["walker"], state["gyro"], seed, strength(robot))
    if case is None:
        return {"seed": seed, "alarm": None}
    knob = recover(case, state["base"], None)[0]
    moved: list = []
    learned = recover(case, state["base"], network(unpack(np.array(theta), robot), state["walker"]), moved)[0]
    return {"seed": seed, "alarm": case.row, "knob": knob, "learned": learned, "offset_rad": np.mean(np.abs(moved or [np.zeros(state["walker"].model.nu)]), 0).round(4).tolist()}


def tested(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The verdict from the test rows: the learned moves against the knob response on the pushes that raised the alarm."""
    alarmed = [r for r in rows if r["alarm"] is not None]
    learned, knob = np.array([r["learned"] for r in alarmed]), np.array([r["knob"] for r in alarmed])
    c = compare(learned, knob, np.random.default_rng(0))
    return {"test": {"pushes": len(rows), "alarmed": len(alarmed), "falls": {"knob": int(knob.sum()), "learned": int(learned.sum())}, "learned_vs_knob": c, "rows": rows},
            "success": c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < 0.05}


def run(robot: str, workers: int) -> None:
    trained = train(robot, workers)
    seeds = range(TEST_SEED[robot], TEST_SEED[robot] + TEST_N)
    progress = Checkpoint(ROOT / f"test-{robot}.json", {"robot": robot, "theta": trained["theta"]})
    rows = progress.collect_in("rows", [(robot, s, trained["theta"]) for s in seeds], test_case, workers)
    result = read_json(OUT) if OUT.exists() else {}
    result[robot] = {"training": {k: v for k, v in trained.items() if k != "theta"}, "theta": trained["theta"]} | tested(rows)
    write_json(OUT, result)
    print(result[robot]["test"], result[robot]["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=tuple(BASE))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.robot, args.workers)
