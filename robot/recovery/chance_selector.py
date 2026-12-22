"""Stage SF: Stage N's per-push choice, learned from each response's fall chance over replays instead of one outcome. Protocol in
report/notes.md. The menu is Stage CF's H1 responses: doing nothing, the knob response and Stage P's moves.

    python -m robot.recovery.chance_selector --workers 16
"""

import argparse
from collections import deque
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import build_episode, respond, to_alarm
from robot.paths import DATA, RESULTS
from robot.recovery.selector import policy, sense
from robot.stages import coin_flip as cf
from robot.stats import bootstrap_ci

ROOT, OUT, TRIALS = DATA / "chance_selector", RESULTS / "chance-selector.json", RESULTS / "chance-selector-trials.json.gz"
PRACTICE_SEED, PRACTICE_N, PRACTICE_K = 2_700_000, 2_000, 5
TEST_SEED, TEST_N, TEST_K = 2_710_000, 1_024, 20
FORCES, ALPHA = (1.0, 2.0), 0.05 / 2
NAMES, MODELS = ["nothing", "knob", "moves"], ("single", "linear", "net", "net_strong_decay")


def pushes(first: int, n: int, k: int) -> list[tuple[int, float, int]]:
    forces = np.random.default_rng([first, 3]).uniform(*FORCES, n)
    return [(first + i, float(f), k) for i, f in enumerate(forces)]


def case(task: tuple[int, float, int]) -> dict[str, Any]:
    """One push walked to its alarm: the reading there and k replays of every response (1 = fell), each on Stage CF's noise streams."""
    seed, strength, k = task
    responses = cf.arms("h1")
    walker, recent = cf.worker["walker"], deque(maxlen=6)
    at, _ = to_alarm(build_episode(walker, seed, strength, True), cf.worker["gyro"], see=recent.append)
    if at is None:
        return {"seed": seed, "strength": strength, "alarm": None}
    row = {"seed": seed, "strength": strength, "alarm": at.row, "x": sense(recent, at.command, walker).tolist()}
    return row | {n: [int(respond(cf.renoised(at, [seed, 2, j]), *responses[n]) is not None) for j in range(k)] for n in NAMES}


def coin_flip_practice(workers: int) -> list[dict[str, Any]]:
    """Stage CF's 1,000 H1 pushes with their 20 replays, and the reading at each alarm walked again."""
    saved = [(s, r) for s in cf.STRENGTHS for r in read_json(cf.ROOT / f"h1-{s}.json")["rows"]["rows"]]
    readings = Checkpoint(ROOT / "coin-flip-readings.json", {"n": len(saved)}).collect_in("rows", [(r["seed"], s, 0) for s, r in saved], case, workers)
    for (_, r), again in zip(saved, readings, strict=True):
        if again["alarm"] != r["alarm"]:
            raise ValueError(f"push {r['seed']} reached its alarm at another row")
    return [again | {n: r[n] for n in NAMES} for (_, r), again in zip(saved, readings, strict=True) if r["alarm"] is not None]


def labelled(rows: list[dict[str, Any]], chances: bool) -> tuple[np.ndarray, np.ndarray]:
    """Readings and labels: each response's share of replays that fell, or only the first replay's outcome."""
    alarmed = [r for r in rows if r["alarm"] is not None]
    return (np.array([r["x"] for r in alarmed], np.float32),
            np.array([[np.mean(r[n]) if chances else r[n][0] for n in NAMES] for r in alarmed], np.float32))


def held_out(x: np.ndarray, y: np.ndarray, model: str) -> float:
    """Expected falls under the labels on held-out practice pushes, five folds, as Stage N."""
    order, total = np.random.default_rng(0).permutation(len(x)), 0.0
    for part in np.array_split(order, 5):
        train = np.setdiff1d(order, part)
        total += float(y[part][np.arange(len(part)), policy(x[train], y[train], model)(x[part])].sum())
    return total


def learned(rows: list[dict[str, Any]], chances: bool) -> tuple[Any, dict[str, Any]]:
    x, y = labelled(rows, chances)
    cv = {m: round(held_out(x, y, m), 3) for m in MODELS}
    chosen = min(MODELS, key=lambda m: cv[m])
    return policy(x, y, chosen), {"cross_validated_falls": cv, "model": chosen}


def sign_flip(d: np.ndarray, rng: np.random.Generator, n: int = 100_000) -> float:
    """Two-sided paired permutation p for a mean difference of zero."""
    observed, hits = abs(d.mean()), 0
    for _ in range(n // 1000):
        hits += int((np.abs(rng.choice([-1.0, 1.0], (1000, len(d))) @ d) / len(d) >= observed - 1e-12).sum())
    return (hits + 1) / (n + 1)


def paired(ours: np.ndarray, theirs: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    d = ours - theirs
    return {"difference": round(float(d.mean()), 5), "ci95": [round(v, 5) for v in bootstrap_ci(d, rng)], "p": sign_flip(d, rng)}


def analysed(practice: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    chance, about_chance = learned(practice, True)
    outcome, about_outcome = learned(practice, False)
    best = int(np.argmin(labelled(practice, True)[1].sum(0)))
    alarmed = [r for r in test if r["alarm"] is not None]
    x = np.array([r["x"] for r in alarmed], np.float32)
    p = np.array([[np.mean(r[n]) for n in NAMES] for r in alarmed])
    picks = {"chance_selector": chance(x), "outcome_selector": outcome(x), "best_single": np.full(len(x), best)}
    a, b = (np.array([[np.mean(r[n][h]) for n in NAMES] for r in alarmed]) for h in (slice(0, TEST_K // 2), slice(TEST_K // 2, None)))
    oracle = (np.take_along_axis(b, a.argmin(1)[:, None], 1)[:, 0] + np.take_along_axis(a, b.argmin(1)[:, None], 1)[:, 0]) / 2
    fell = {k: p[np.arange(len(p)), v] for k, v in picks.items()} | {"true_per_push": oracle}
    strong = np.array([r["strength"] >= 1.5 for r in alarmed])
    rng = np.random.default_rng(0)
    vs_single, vs_outcome = paired(fell["chance_selector"], fell["best_single"], rng), paired(fell["chance_selector"], fell["outcome_selector"], rng)
    gap = fell["best_single"].mean() - fell["true_per_push"].mean()
    return {
        "practice": {"pushes": len(practice), "alarmed": len(labelled(practice, True)[0]), "best_single": NAMES[best],
                     "chance_selector": about_chance, "outcome_selector": about_outcome},
        "test": {"pushes": len(test), "alarmed": len(alarmed),
                 "falls_per_push": {k: round(float(v.mean()), 4) for k, v in fell.items()},
                 "by_strength": {band: {k: round(float(v[m].mean()), 4) for k, v in fell.items()} | {"pushes": int(m.sum())}
                                 for band, m in (("1.0-1.5", ~strong), ("1.5-2.0", strong))},
                 "picks": {k: {n: int((v == i).sum()) for i, n in enumerate(NAMES)} for k, v in picks.items()},
                 "share_of_true_headroom": round(float((fell["best_single"].mean() - fell["chance_selector"].mean()) / gap), 3) if gap > 0 else None,
                 "chance_vs_single": vs_single, "chance_vs_outcome": vs_outcome,
                 "outcome_vs_single": paired(fell["outcome_selector"], fell["best_single"], rng)},
        "verdicts": {"sf1": vs_single["difference"] < 0 and vs_single["p"] < ALPHA, "sf2": vs_outcome["difference"] < 0 and vs_outcome["p"] < ALPHA},
    }


def run(workers: int) -> None:
    practice = coin_flip_practice(workers)
    practice += Checkpoint(ROOT / "practice.json", {"first": PRACTICE_SEED, "n": PRACTICE_N, "k": PRACTICE_K}).collect_in(
        "rows", pushes(PRACTICE_SEED, PRACTICE_N, PRACTICE_K), case, workers)
    test = Checkpoint(ROOT / "test.json", {"first": TEST_SEED, "n": TEST_N, "k": TEST_K}).collect_in("rows", pushes(TEST_SEED, TEST_N, TEST_K), case, workers)
    result = analysed(practice, test)
    write_json(OUT, result)
    write_trials(TRIALS, {"practice": practice, "test": test})
    print(result["test"]["falls_per_push"], result["verdicts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
