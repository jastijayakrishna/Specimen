"""Stage Q: is the learned add-on (Stage P) better than the obvious alternatives? Protocol in report/notes.md.

Three rivals on the same fresh H1 pushes: (1) retraining the walker itself (its actor layers) with the same evolution strategies,
practice pushes and budget, keeping the knob response at its own recalibrated alarm; (2) a classical hip-and-ankle balance
feedback in the same joint-offset space, tuned on the same practice; (3) the learned moves replayed open-loop (the mean practice
offset at each step, the same for every push), which tells whether the network reacts to the push.

    python -m robot.baselines --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.learn import compare
from robot.levers import steps
from robot.new_moves import ACT_S, BATCH, CHECK, GENERATIONS, LIMIT, POPULATION, VALIDATION_N, alarm, network, practice_seeds, recover, score, unpack
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import setup as stage_p_setup
from robot.new_moves import state as stage_p
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH, realistic_walker
from robot.selector import menu
from robot.sensors import TriggerWatch, threshold_matching
from robot.support.score import held_score
from robot.validation import HORIZON, build_episode, walk_baseline
from robot.walker import CTRL_HZ, Walker, fallen

ROOT, OUT = DATA / "baselines", RESULTS / "baselines.json"
ROBOT, BASE = "h1", "realistic_0"
TEST_SEED, TEST_N, QUIET = 836_000, 512, range(836_600, 836_660)
SIGMA, RATE = 0.02, 0.012  # actor noise scaled so the joint-target noise matches Stage P's (about 0.03 rad)
PITCH, ANKLE, ROLL = [2, 7], [4, 9], [1, 6]
GAINS_N, GAINS_TRAIN, GAINS_TOP = 256, 300, 5
ALPHA = 0.05 / 3


def actor(walker: Walker) -> list[torch.Tensor]:
    return [p for name, p in walker.policy.named_parameters() if name.startswith("actor")]


def retrain(walker: Walker, original: list[torch.Tensor], delta: np.ndarray) -> None:
    """Set the walker's actor layers to the original weights plus delta."""
    at = 0
    with torch.no_grad():
        for p, o in zip(actor(walker), original, strict=True):
            p.copy_(o + torch.from_numpy(delta[at : at + o.numel()].reshape(o.shape)).float())
            at += o.numel()


def whole(walker: Walker, gyro: float, base: tuple[Any, ...], seed: int, strength: float | None) -> tuple[bool, float]:
    """A full episode with the knob response at the gyro alarm: (fell, share of the clock survived)."""
    run = build_episode(walker, seed, strength, True)
    command, watch = walker.cmd.copy(), TriggerWatch(np.inf, gyro, None)
    for i in range(HORIZON):
        row = run.step()
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return True, (i + 1) / HORIZON
        if "gyro" in watch.see(row):
            for k, row in enumerate(steps(run, base, row["felt_v"].copy(), command, HORIZON - i - 1)):
                if fallen(row["height"], row["tilt"], walker.fall_height):
                    return True, (i + k + 2) / HORIZON
            break
    return False, 1.0


def feedback(gains: np.ndarray) -> Any:
    """Hip-and-ankle balance feedback: pitch from the gravity reading and pitch rate, roll the same, both legs alike."""

    def move(row: dict[str, Any], _: int) -> np.ndarray:
        out = np.zeros(10)
        g, w = row["gravity"], row["gyro"]
        out[PITCH] = gains[0] * g[0] + gains[1] * w[1]
        out[ANKLE] = gains[2] * g[0] + gains[3] * w[1]
        out[ROLL] = gains[4] * g[1] + gains[5] * w[0]
        return np.clip(out, -LIMIT, LIMIT)

    return move


def replay(trajectory: np.ndarray) -> Any:
    return lambda _row, k: trajectory[k - 1]


worker: dict[str, Any] = {}


def setup(seeds: list[tuple[int, float]]) -> None:
    walker, gyro = realistic_walker(ROBOT)
    worker.update(walker=walker, gyro=gyro, base=menu(ROBOT)[BASE], original=[p.detach().clone() for p in actor(walker)], seeds=seeds)


def episodes(task: tuple[list[np.ndarray], list[int]]) -> list[list[float]]:
    deltas, ids = task
    w = worker["walker"]
    out = []
    for delta in deltas:
        retrain(w, worker["original"], delta)
        out.append([score(*whole(w, worker["gyro"], worker["base"], *worker["seeds"][i])) for i in ids])
    return out


def finetune(workers: int) -> dict[str, Any]:
    """Stage P's evolution strategies, population, batches and generations, on the walker's actor layers from the pretrained weights."""
    seeds = practice_seeds(ROBOT)
    size = sum(p.numel() for p in actor(realistic_walker(ROBOT)[0]))
    progress = Checkpoint(ROOT / "finetune.json", {"sigma": SIGMA, "rate": RATE, "size": size})
    rng = np.random.default_rng([TEST_SEED, 7])
    history = progress.rows.setdefault("generations", [])
    delta = np.array(history[-1]["delta"]) if history else np.zeros(size)
    validation, train_ids = list(range(VALIDATION_N)), np.arange(VALIDATION_N, len(seeds))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(seeds,)) as pool:

        def scores(deltas: list[np.ndarray], ids: list[int]) -> np.ndarray:
            parts = [ids[i::workers] for i in range(workers)]
            done = list(pool.map(episodes, [(deltas, p) for p in parts]))
            out = np.zeros((len(deltas), len(ids)))
            for k, part in enumerate(parts):
                for j, i in enumerate(part):
                    out[:, ids.index(i)] = np.array(done[k])[:, j]
            return out

        if not history:
            progress.rows["original_validation"] = [float(scores([delta], validation)[0].mean())]
        for g in range(len(history), GENERATIONS):
            batch = rng.choice(train_ids, BATCH, replace=False).tolist()
            noise = rng.normal(size=(POPULATION // 2, size))
            fitness = scores([delta + SIGMA * e for e in noise] + [delta - SIGMA * e for e in noise], batch).mean(1)
            ranks = np.argsort(np.argsort(fitness)) / (len(fitness) - 1) - 0.5
            delta = delta + RATE / (POPULATION * SIGMA) * ((ranks[: POPULATION // 2] - ranks[POPULATION // 2 :]) @ noise)
            row = {"generation": g, "batch_fitness": float(fitness.mean()), "delta": delta.tolist()}
            if (g + 1) % CHECK == 0:
                row["validation"] = float(scores([delta], validation)[0].mean())
            history.append(row)
            progress.save()
            print("finetune", g, round(row["batch_fitness"], 3), row.get("validation"), flush=True)
    original = {"generation": -1, "validation": progress.rows["original_validation"][0], "delta": np.zeros(size).tolist()}
    best = max([original, *(h for h in history if "validation" in h)], key=lambda h: h["validation"])
    return {
        "original_validation": original["validation"],
        "best": {k: best[k] for k in ("generation", "validation")},
        "delta": best["delta"],
        "curve": [(h["generation"], h["batch_fitness"], h.get("validation")) for h in history],
    }


def gain_scores(task: tuple[list[np.ndarray], list[int]]) -> list[list[float]]:
    candidates, ids = task
    w, base = stage_p["walker"], stage_p["base"]
    return [[score(*recover(w, stage_p["cases"][i], base, feedback(g))) for i in ids] for g in candidates]


def trace(task: tuple[list[float], list[int]]) -> list[np.ndarray]:
    """The learned network's signed offsets at each step after the alarm, on the given practice alarm states (missing once fallen)."""
    theta, ids = task
    w, out = stage_p["walker"], []
    for i in ids:
        moved: list = []
        recover(w, stage_p["cases"][i], stage_p["base"], network(unpack(np.array(theta), ROBOT), w), moved)
        steps_ = np.full((int(ACT_S * CTRL_HZ), w.model.nu), np.nan)
        steps_[: len(moved)] = moved
        out.append(steps_)
    return out


def practice_side(theta: list[float], workers: int) -> dict[str, Any]:
    """Tune the feedback gains by random search and record the open-loop trajectory, all on Stage P's practice alarm states."""
    progress = Checkpoint(ROOT / "practice.json", {"gains": GAINS_N})
    if "gains" not in progress.rows:
        rng = np.random.default_rng([TEST_SEED, 11])
        scale = np.array([3, 0.3, 3, 0.3, 3, 0.3])
        candidates = [np.zeros(6)] + [rng.uniform(-scale, scale) for _ in range(GAINS_N)]
        with ProcessPoolExecutor(workers, initializer=stage_p_setup, initargs=(ROBOT, practice_seeds(ROBOT))) as pool:
            total = len(practice_seeds(ROBOT))
            train = list(range(VALIDATION_N, VALIDATION_N + GAINS_TRAIN))
            parts = [train[i::workers] for i in range(workers)]
            done = np.concatenate([np.array(d) for d in pool.map(gain_scores, [(candidates, p) for p in parts])], 1).mean(1)
            top = np.argsort(-done)[:GAINS_TOP]
            validation = list(range(VALIDATION_N))
            parts = [validation[i::workers] for i in range(workers)]
            checked = np.concatenate([np.array(d) for d in pool.map(gain_scores, [([candidates[t] for t in top], p) for p in parts])], 1).mean(1)
            chosen = candidates[top[int(np.argmax(checked))]]
            ids = list(range(VALIDATION_N, total))
            parts = [ids[i::workers] for i in range(workers)]
            traces = [t for chunk in pool.map(trace, [(theta, p) for p in parts]) for t in chunk]
        progress.rows["gains"] = [chosen.tolist()]
        progress.rows["gain_scores"] = [{"train": float(done[t]), "validation": float(v)} for t, v in zip(top, checked, strict=True)]
        progress.rows["trajectory"] = [np.nanmean(traces, 0).tolist()]
        progress.save()
    return {"gains": progress.rows["gains"][0], "top": progress.rows["gain_scores"], "trajectory": progress.rows["trajectory"][0]}


def quiet(delta: list[float] | None) -> dict[str, Any]:
    """Sixty quiet walks: falls, the gyro threshold the sensor study's rule gives, and velocity tracking error."""
    walker, _ = realistic_walker(ROBOT)
    if delta is not None:
        retrain(walker, [p.detach().clone() for p in actor(walker)], np.array(delta))
    peaks, errors, falls = [], [], 0
    for seed in QUIET:
        watch, _, fall, error = walk_baseline(build_episode(walker, seed, None, True), np.inf, np.inf, track=True)
        falls += fall is not None
        peaks.append(float(held_score(watch.tilt).max(initial=-np.inf)))
        errors.append(float(np.mean(error)))
    threshold, hits = threshold_matching(peaks, len(peaks) // 20) if falls == 0 else (None, None)  # a walker that falls quietly cannot be calibrated
    return {"falls": falls, "gyro": threshold, "hits": hits, "tracking_error_m_s": float(np.mean(errors))}


def test_case(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    seed, plan = task
    if not worker:
        setup([])
        worker["tuned"] = realistic_walker(ROBOT)[0]
        retrain(worker["tuned"], [p.detach().clone() for p in actor(worker["tuned"])], np.array(plan["delta"]))
        worker["moves"] = {
            "learned": network(unpack(np.array(plan["theta"]), ROBOT), worker["walker"]),
            "open_loop": replay(np.array(plan["trajectory"])),
            "feedback": feedback(np.array(plan["gains"])),
        }
    w, strength = worker["walker"], TEST_STRENGTH[ROBOT]
    row: dict[str, Any] = {"seed": seed, "retrained": whole(worker["tuned"], plan["tuned_gyro"], worker["base"], seed, strength)[0]}
    case = alarm(w, worker["gyro"], seed, strength)
    if case is None:
        fell = whole(w, np.inf, worker["base"], seed, strength)[0]
        return row | {"alarm": None} | dict.fromkeys(("knob", *worker["moves"]), fell)
    row |= {"alarm": case["row"], "knob": recover(w, case, worker["base"], None)[0]}
    return row | {name: recover(w, case, worker["base"], move)[0] for name, move in worker["moves"].items()}


def run(workers: int) -> None:
    theta = read_json(STAGE_P)[ROBOT]["theta"]
    tuned = finetune(workers)
    side = practice_side(theta, workers)
    with ProcessPoolExecutor(2) as pool:
        walking = dict(zip(("original", "retrained"), pool.map(quiet, [None, tuned["delta"]]), strict=True))
    plan = {"theta": theta, "delta": tuned["delta"], "tuned_gyro": walking["retrained"]["gyro"] or walking["original"]["gyro"]} | side
    seeds = list(range(TEST_SEED, TEST_SEED + TEST_N))
    progress = Checkpoint(ROOT / "test.json", {"seeds": [seeds[0], len(seeds)]})
    done = len(progress.rows.get("rows", []))
    with ProcessPoolExecutor(workers) as pool:
        results = iter(pool.map(test_case, [(s, plan) for s in seeds[done:]]))
        rows = progress.collect("rows", seeds, lambda _: next(results))
    fell = {k: np.array([r[k] for r in rows]) for k in ("knob", "learned", "open_loop", "feedback", "retrained")}
    rng = np.random.default_rng(0)
    against = {k: compare(fell["learned"], fell[k], rng) for k in ("retrained", "open_loop", "feedback", "knob")}
    result = {
        "finetune": {k: v for k, v in tuned.items() if k != "delta"},
        "feedback": {"gains": side["gains"], "top": side["top"]},
        "quiet_walking": walking,
        "test": {"pushes": len(rows), "alarmed": sum(r["alarm"] is not None for r in rows), "falls": {k: int(v.sum()) for k, v in fell.items()}, "learned_vs": against, "rows": rows},
        "verdicts": {k: {"learned_better": against[k]["difference_in_fall_rate"] < 0 and against[k]["mcnemar_p"] < ALPHA, "learned_worse": against[k]["difference_in_fall_rate"] > 0 and against[k]["mcnemar_p"] < ALPHA} for k in ("retrained", "open_loop", "feedback")},
    }
    write_json(OUT, result)
    print(result["test"]["falls"], result["verdicts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
