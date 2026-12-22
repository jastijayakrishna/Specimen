"""Antithetic evolution strategies with rank-shaped scores, saved every generation. A run stopped and started again is the run done in one go."""

from collections.abc import Callable
from concurrent.futures import Executor
from typing import Any

import numpy as np
from scipy.stats import rankdata

from robot.checkpoint import Checkpoint

POPULATION, BATCH, GENERATIONS, CHECK = 48, 60, 80, 10      # members per generation, practice pushes each is scored on, generations, generations between validations
SIGMA, RATE, VALIDATION_N = 0.05, 0.03, 200                 # Stage P's noise and step, and its first 200 practice cases kept for validation


def spread(pool: Executor, workers: int, evaluate: Callable[[tuple[list[np.ndarray], list[int]]], Any], thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
    """Every parameter vector's score on every case, the cases dealt out among the workers: [vector, case]."""
    out = np.zeros((len(thetas), len(ids)))
    for k, scores in enumerate(pool.map(evaluate, [(thetas, ids[k::workers]) for k in range(workers)])):
        out[:, k::workers] = scores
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
        ranks = (rankdata(fitness) - 1) / (len(fitness) - 1) - 0.5    # tied fitness, tied rank: equal scores teach nothing
        theta = theta + rate / (POPULATION * sigma) * ((ranks[: POPULATION // 2] - ranks[POPULATION // 2 :]) @ noise)
        row = {"generation": g, "batch_fitness": float(fitness.mean()), key: theta.tolist()}
        if (g + 1) % CHECK == 0:
            row["validation"] = float(score([theta], validation)[0].mean())
        history.append(row)
        progress.save()
        print(label, g, round(row["batch_fitness"], 3), row.get("validation"), flush=True)
    return history


def learn(progress: Checkpoint, rng: np.random.Generator, shapes: list[tuple[int, ...]], pool: Executor, workers: int,
          evaluate: Callable[[tuple[list[np.ndarray], list[int]]], Any], cases: int, label: str) -> dict[str, Any]:
    """Stage P's training of a two-layer network: its first layer starts random and its output layer at zero, so it starts as the
    response it adds to. It trains on the practice cases after the first VALIDATION_N, and the best-validated mean is kept."""
    theta = np.zeros(sum(int(np.prod(s)) for s in shapes))
    first = int(np.prod(shapes[0]))
    theta[:first] = rng.normal(0, 1 / np.sqrt(shapes[0][1]), first)
    validation = list(range(VALIDATION_N))

    def scores(thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
        return spread(pool, workers, evaluate, thetas, ids)

    if not progress.rows.get("generations"):
        progress.rows["knob_validation"] = [float(scores([np.zeros_like(theta)], validation)[0].mean())]
    history = evolve(progress, "theta", theta, rng, scores, np.arange(VALIDATION_N, cases), validation, SIGMA, RATE, label)
    best = max((h for h in history if "validation" in h), key=lambda h: h["validation"])
    return {
        "knob_validation": progress.rows["knob_validation"][0],
        "best": {k: best[k] for k in ("generation", "validation")},
        "theta": best["theta"],
        "curve": [(h["generation"], h["batch_fitness"], h.get("validation")) for h in history],
    }
