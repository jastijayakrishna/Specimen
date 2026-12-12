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
from robot.learn import compare
from robot.levers import steps
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH, realistic_walker
from robot.selector import menu
from robot.sensors import TriggerWatch
from robot.validation import HORIZON, build_episode
from robot.walker import CTRL_HZ, Walker, fallen

ROOT = DATA / "new_moves"
OUT = RESULTS / "new-moves.json"
BASE = {"g1": "realistic_0", "h1": "realistic_0"}
FORCES = {"g1": (1.15, 1.45), "h1": (1.0, 1.6)}  # practice leans hard: most milder pushes end upright anyway
PRACTICE_SEED, PRACTICE_N, VALIDATION_N = {"g1": 840_000, "h1": 842_000}, 800, 200
TEST_SEED, TEST_N = {"g1": 846_000, "h1": 847_000}, 512
ACT_S, LIMIT, HIDDEN = 1.5, 0.25, 16
POPULATION, BATCH, SIGMA, RATE, GENERATIONS, CHECK = 48, 60, 0.05, 0.03, 80, 10


def size(walker: Walker) -> tuple[int, int]:
    return 2 * walker.model.nu + 12, walker.model.nu


@cache
def shapes(robot: str) -> list[tuple[int, ...]]:
    inputs, outputs = size(realistic_walker(robot)[0])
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


def alarm(walker: Walker, gyro: float, seed: int, strength: float) -> dict[str, Any] | None:
    """A push walked to its gyro alarm: the saved state, the felt velocity and the command. None without an alarm or after a fall."""
    run = build_episode(walker, seed, strength, True)
    command, watch = walker.cmd.copy(), TriggerWatch(np.inf, gyro, None)
    for i in range(HORIZON):
        row = run.step()
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return None
        if "gyro" in watch.see(row):
            return {"run": run, "state": run.save(), "felt": row["felt_v"].copy(), "command": command, "row": i, "seed": seed}
    return None


def network(layers: list[np.ndarray], walker: Walker) -> Callable[[dict[str, Any], int], np.ndarray]:
    return lambda row, k: offset(layers, row, walker, k)


def recover(walker: Walker, case: dict[str, Any], base: tuple[Any, ...], move: Callable[[dict[str, Any], int], np.ndarray] | None, moved: list | None = None) -> tuple[bool, float]:
    """The knob response from the alarm, with the move's joint offsets for ACT_S: (fell, share of the remaining clock survived)."""
    run = case["run"]
    run.load(case["state"])
    left = HORIZON - run.row
    for k, row in enumerate(steps(run, base, case["felt"], case["command"], left)):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return True, (k + 1) / left
        if move is not None and k < ACT_S * CTRL_HZ:
            delta = move(row, k + 1).astype(np.float32)
            walker.target = walker.target + delta
            if moved is not None:
                moved.append(delta)
    return False, 1.0


def score(fell: bool, survived: float) -> float:
    return (0.0 if fell else 1.0) + 0.5 * survived


state: dict[str, Any] = {}


def setup(robot: str, seeds: list[tuple[int, float]]) -> None:
    walker, gyro = realistic_walker(robot)
    cases = [alarm(walker, gyro, s, f) for s, f in seeds]
    state.update(robot=robot, walker=walker, base=menu(robot)[BASE[robot]], cases=[c for c in cases if c is not None])


def evaluate(task: tuple[list[np.ndarray], list[int]]) -> list[list[float]]:
    """Each parameter vector's scores on the given practice cases."""
    thetas, indices = task
    w, base = state["walker"], state["base"]
    return [[score(*recover(w, state["cases"][i], base, network(unpack(theta, state["robot"]), w))) for i in indices] for theta in thetas]


def practice_seeds(robot: str) -> list[tuple[int, float]]:
    forces = np.random.default_rng([PRACTICE_SEED[robot], 3]).uniform(*FORCES[robot], PRACTICE_N)
    return [(PRACTICE_SEED[robot] + i, float(f)) for i, f in enumerate(forces)]


def train(robot: str, workers: int) -> dict[str, Any]:
    """Antithetic evolution strategies with rank-shaped scores; the mean is kept when it scores best on the validation cases."""
    progress = Checkpoint(ROOT / f"train-{robot}.json", {"robot": robot, "population": POPULATION, "batch": BATCH, "sigma": SIGMA, "rate": RATE})
    rng = np.random.default_rng([PRACTICE_SEED[robot], 7])
    theta = np.zeros(count(robot))
    shapes_ = shapes(robot)
    theta[: int(np.prod(shapes_[0]))] = rng.normal(0, 1 / np.sqrt(shapes_[0][1]), int(np.prod(shapes_[0])))
    history = progress.rows.setdefault("generations", [])
    if history:
        theta = np.array(history[-1]["theta"])
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(robot, practice_seeds(robot))) as pool:
        total = pool.submit(len_cases).result()
        validation, train_ids = list(range(VALIDATION_N)), np.arange(VALIDATION_N, total)

        def scores(thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
            parts = [ids[i::workers] for i in range(workers)]
            done = list(pool.map(evaluate, [(thetas, p) for p in parts]))
            out = np.zeros((len(thetas), len(ids)))
            for k, part in enumerate(parts):
                for j, i in enumerate(part):
                    out[:, ids.index(i)] = np.array(done[k])[:, j]
            return out

        if not history:
            base = scores([np.zeros_like(theta)], validation)[0]
            progress.rows["knob_validation"] = [float(base.mean())]
        for g in range(len(history), GENERATIONS):
            batch = rng.choice(train_ids, BATCH, replace=False).tolist()
            noise = rng.normal(size=(POPULATION // 2, len(theta)))
            members = [theta + SIGMA * e for e in noise] + [theta - SIGMA * e for e in noise]
            fitness = scores(members, batch).mean(1)
            ranks = np.argsort(np.argsort(fitness)) / (len(fitness) - 1) - 0.5
            theta = theta + RATE / (POPULATION * SIGMA) * ((ranks[: POPULATION // 2] - ranks[POPULATION // 2 :]) @ noise)
            row = {"generation": g, "batch_fitness": float(fitness.mean()), "theta": theta.tolist()}
            if (g + 1) % CHECK == 0:
                row["validation"] = float(scores([theta], validation)[0].mean())
            history.append(row)
            progress.save()
            print(robot, g, round(row["batch_fitness"], 3), row.get("validation"), flush=True)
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
        walker, gyro = realistic_walker(robot)
        state.update(robot=robot, walker=walker, gyro=gyro, base=menu(robot)[BASE[robot]])
    case = alarm(state["walker"], state["gyro"], seed, TEST_STRENGTH[robot])
    if case is None:
        return {"seed": seed, "alarm": None}
    knob = recover(state["walker"], case, state["base"], None)[0]
    moved: list = []
    learned = recover(state["walker"], case, state["base"], network(unpack(np.array(theta), robot), state["walker"]), moved)[0]
    return {"seed": seed, "alarm": case["row"], "knob": knob, "learned": learned, "offset_rad": np.mean(np.abs(moved or [np.zeros(state["walker"].model.nu)]), 0).round(4).tolist()}


def run(robot: str, workers: int) -> None:
    trained = train(robot, workers)
    seeds = range(TEST_SEED[robot], TEST_SEED[robot] + TEST_N)
    progress = Checkpoint(ROOT / f"test-{robot}.json", {"robot": robot, "theta": trained["theta"]})
    done = len(progress.rows.get("rows", []))
    with ProcessPoolExecutor(workers) as pool:
        results = iter(pool.map(test_case, [(robot, s, trained["theta"]) for s in seeds[done:]]))
        rows = progress.collect("rows", list(seeds), lambda _: next(results))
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
    parser.add_argument("robot", choices=("g1", "h1"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.robot, args.workers)
