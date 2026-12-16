"""Stage P: the robot learns new moves, joint by joint, beyond the six knobs. Protocol in report/notes.md.

On top of the best six-knob response, a small network reads the robot's sensors every control step for 1.5 s after the alarm and
adds its own offset to every leg joint's target. It starts at zero (the knob response itself) and is trained by evolution
strategies on practice pushes, scored only by whether and how long the robot stays up.

    python -m robot.new_moves
"""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.core import HORIZON, KNOBS, Alarm, build_episode, limited, realistic_walker, respond, response, to_alarm
from robot.evolve import BATCH, POPULATION, evolve, spread
from robot.paths import DATA, RESULTS
from robot.playground import SPECS, out, realistic
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.stats import compare
from robot.walker import CTRL_HZ, Walker

ROOT = DATA / "new_moves"
OUT = RESULTS / "new-moves.json"
BASE = {"g1": "realistic_0", "h1": "realistic_0", "t1": "t1_0", "pg_g1": "pg_g1_2", "bh2": "bh2_1"}
FORCES = {"g1": (1.15, 1.45), "h1": (1.0, 1.6), "t1": (0.6, 1.0), "pg_g1": (1.4, 1.8), "bh2": (0.8, 1.2)}  # practice leans hard: most milder pushes end upright anyway
PRACTICE_SEED, PRACTICE_N, VALIDATION_N = {"g1": 840_000, "h1": 842_000, "t1": 1_040_000, "pg_g1": 1_140_000, "bh2": 1_340_000}, 800, 200
TEST_SEED, TEST_N = {"g1": 846_000, "h1": 847_000, "t1": 1_050_000, "pg_g1": 1_150_000, "bh2": 1_350_000}, 512
LIMIT, HIDDEN = 0.25, 16
SIGMA, RATE = 0.05, 0.03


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


def count(robot: str) -> int:
    return sum(int(np.prod(s)) for s in shapes(robot))


def offset(layers: list[np.ndarray], row: dict[str, Any], walker: Walker, since: int) -> np.ndarray:
    """The joint-target offset from what the robot senses now; zero output layer means no change."""
    t = since / CTRL_HZ
    s = np.concatenate([row["q"] - walker.default, 0.1 * row["qd"], row["gyro"], row["gravity"], row["felt_v"], [t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]])
    w1, b1, w2, b2 = layers
    return LIMIT * np.tanh(w2 @ np.tanh(w1 @ s + b1) + b2)


def alarm(walker: Walker, gyro: float, seed: int, strength: float) -> Alarm | None:
    """A forced push walked to its gyro alarm. None without an alarm or after a fall."""
    return to_alarm(build_episode(walker, seed, strength, True), gyro)[0]


def network(layers: list[np.ndarray], walker: Walker) -> Callable[[dict[str, Any], int], np.ndarray]:
    return lambda row, k: offset(layers, row, walker, k)


def arms(walker: Walker, gyro: float, seed: int, strength: float, base: tuple[Any, ...], moves: dict[str, Any]) -> dict[str, Any]:
    """A push walked to its gyro alarm, then whether each move (None: the knob response alone) fell from the state saved there."""
    at = alarm(walker, gyro, seed, strength)
    return {"seed": seed, "alarm": None} if at is None else {"seed": seed, "alarm": at.row} | {k: recover(at, base, m)[0] for k, m in moves.items()}


def recover(case: Alarm, base: tuple[Any, ...], move: Callable[[dict[str, Any], int], np.ndarray] | None, moved: list | None = None) -> tuple[bool, float]:
    """The knob response from the alarm, with the move's joint offsets: (fell, share of the rest of the run survived)."""
    fall = respond(case, base, move, moved)
    return fall is not None, 1.0 if fall is None else (fall - case.row) / (HORIZON - case.row - 1)


def score(fell: bool, survived: float) -> float:
    return (0.0 if fell else 1.0) + 0.5 * survived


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
    """Antithetic evolution strategies with rank-shaped scores; the mean is kept when it scores best on the validation cases.

    start: the first practice seed (Stage P's by default); setting: as in setup."""
    start = PRACTICE_SEED[robot] if start is None else start
    progress = Checkpoint(ROOT / f"train-{robot}{'' if start == PRACTICE_SEED[robot] else f'-{start}'}.json", {"robot": robot, "population": POPULATION, "batch": BATCH, "sigma": SIGMA, "rate": RATE})
    rng = np.random.default_rng([start, 7])
    theta = np.zeros(count(robot))
    first = shapes(robot)[0]
    theta[: int(np.prod(first))] = rng.normal(0, 1 / np.sqrt(first[1]), int(np.prod(first)))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(robot, practice_seeds(robot, start), setting)) as pool:
        validation = list(range(VALIDATION_N))

        def scores(thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
            return spread(pool, workers, evaluate, thetas, ids)

        if not progress.rows.get("generations"):
            progress.rows["knob_validation"] = [float(scores([np.zeros_like(theta)], validation)[0].mean())]
        history = evolve(progress, "theta", theta, rng, scores, np.arange(VALIDATION_N, pool.submit(len_cases).result()), validation, SIGMA, RATE, robot)
    checked = [h for h in history if "validation" in h]
    best = max(checked, key=lambda h: h["validation"])
    return {
        "knob_validation": progress.rows["knob_validation"][0],
        "best": {k: best[k] for k in ("generation", "validation")},
        "theta": best["theta"],
        "curve": [(h["generation"], h["batch_fitness"], h.get("validation")) for h in history],
    }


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


def run(robot: str, workers: int) -> None:
    trained = train(robot, workers)
    seeds = range(TEST_SEED[robot], TEST_SEED[robot] + TEST_N)
    progress = Checkpoint(ROOT / f"test-{robot}.json", {"robot": robot, "theta": trained["theta"]})
    rows = progress.collect_in("rows", [(robot, s, trained["theta"]) for s in seeds], test_case, workers)
    alarmed = [r for r in rows if r["alarm"] is not None]
    learned, knob = np.array([r["learned"] for r in alarmed]), np.array([r["knob"] for r in alarmed])
    result = read_json(OUT) if OUT.exists() else {}
    result[robot] = {
        "training": {k: v for k, v in trained.items() if k != "theta"},
        "theta": trained["theta"],
        "test": {
            "pushes": len(rows),
            "alarmed": len(alarmed),
            "falls": {"knob": int(knob.sum()), "learned": int(learned.sum())},
            "learned_vs_knob": compare(learned, knob, np.random.default_rng(0)),
            "rows": rows,
        },
    }
    s = result[robot]["test"]["learned_vs_knob"]
    result[robot]["success"] = s["difference_in_fall_rate"] < 0 and s["mcnemar_p"] < 0.05
    write_json(OUT, result)
    print(result[robot]["test"], result[robot]["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=tuple(BASE))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.robot, args.workers)
