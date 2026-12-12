"""Antithetic evolution strategies with rank-shaped scores, saved every generation. A run stopped and started again is the run done in one go."""

from collections.abc import Callable
from concurrent.futures import Executor
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint

POPULATION, BATCH, GENERATIONS, CHECK = 48, 60, 80, 10      # members per generation, practice pushes each is scored on, generations, generations between validations


def spread(pool: Executor, workers: int, evaluate: Callable[[tuple[list[np.ndarray], list[int]]], Any], thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
    """Every parameter vector's score on every case, the cases dealt out among the workers: [vector, case]."""
    parts = [ids[i::workers] for i in range(workers)]
    done = list(pool.map(evaluate, [(thetas, p) for p in parts]))
    out = np.zeros((len(thetas), len(ids)))
    for k, part in enumerate(parts):
        for j, i in enumerate(part):
            out[:, ids.index(i)] = np.array(done[k])[:, j]
    return out


def evolve(
    progress: Checkpoint,
    key: str,
    theta: np.ndarray,
    rng: np.random.Generator,
    score: Callable[[list[np.ndarray], list[int]], np.ndarray],
    train: np.ndarray,
    validation: list[int],
    sigma: float,
    rate: float,
    label: str,
) -> list[dict[str, Any]]:
    """The generations, each saved as it ends with its parameters under `key`, and every CHECK-th scored on the validation cases.

    score(parameter vectors, case ids): [vector, case]. A resumed run first draws what the saved generations drew."""
    history = progress.rows.setdefault("generations", [])
    for _ in history:
        rng.choice(train, BATCH, replace=False)
        rng.normal(size=(POPULATION // 2, len(theta)))
    if history:
        theta = np.array(history[-1][key])
    for g in range(len(history), GENERATIONS):
        batch = rng.choice(train, BATCH, replace=False).tolist()
        noise = rng.normal(size=(POPULATION // 2, len(theta)))
        fitness = score([theta + sigma * e for e in noise] + [theta - sigma * e for e in noise], batch).mean(1)
        ranks = np.argsort(np.argsort(fitness)) / (len(fitness) - 1) - 0.5
        theta = theta + rate / (POPULATION * sigma) * ((ranks[: POPULATION // 2] - ranks[POPULATION // 2 :]) @ noise)
        row = {"generation": g, "batch_fitness": float(fitness.mean()), key: theta.tolist()}
        if (g + 1) % CHECK == 0:
            row["validation"] = float(score([theta], validation)[0].mean())
        history.append(row)
        progress.save()
        print(label, g, round(row["batch_fitness"], 3), row.get("validation"), flush=True)
    return history
