"""Stage CF: how much of a push's outcome is already decided at the alarm? Protocol in report/notes.md.

Each fresh push is walked to its gyro alarm and every response is replayed K times from that same state: once per fresh sensor-noise
stream ("noise"), and, for the knob response, once per imperceptible nudge of the pelvis velocity with the sensors exact ("physics").
A push whose replays both fall and stand is a coin flip; no rule that reads the alarm state can call it.

    python -m robot.stages.coin_flip --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import Alarm, alarm, knob, lever, network, realistic_walker, respond
from robot.paths import DATA, RESULTS
from robot.stats import at_least

ROOT, OUT, TRIALS = DATA / "coin_flip", RESULTS / "coin-flip.json", RESULTS / "coin-flip-trials.json.gz"
STRENGTHS, N, K, NUDGE = (1.0, 1.25, 1.5, 1.75, 2.0), 200, 20, 1e-4      # m/s of pelvis velocity: far below what any sensor reads
SEED = {"h1": 2_000_000, "g1": 2_010_000}                                # + 1,000 per strength
MOVES, HIDDEN = RESULTS / "new-moves.json", 16                            # the push-recovery study's learned joint moves: a network of one hidden layer
BOUND = 0.10                                                             # the smallest coin-flip share that counts as real

worker: dict[str, Any] = {}


def arms(robot: str) -> dict[str, Any]:
    """Response name -> (lever, joint moves or None)."""
    if worker.get("robot") != robot:
        walker, gyro = realistic_walker(robot)
        found = knob(robot)
        out: dict[str, Any] = {"nothing": (lever(), None), "knob": (found, None)}
        if robot == "h1":
            joints = walker.model.nu
            sizes = [(HIDDEN, 2 * joints + 12), (HIDDEN,), (joints, HIDDEN), (joints,)]
            layers = np.split(np.array(read_json(MOVES)["h1"]["theta"]), np.cumsum([np.prod(s) for s in sizes])[:-1])
            out["moves"] = (found, network([part.reshape(s) for part, s in zip(layers, sizes, strict=True)], walker))
        worker.update(robot=robot, walker=walker, gyro=gyro, arms=out)
    return worker["arms"]


def with_state(at: Alarm, state: tuple[Any, ...]) -> Alarm:
    return Alarm(at.run, state, at.felt, at.command, at.row)


def renoised(at: Alarm, stream: list[int]) -> Alarm:
    """The same alarm state with the sensor noise from here on drawn from another stream."""
    row, walker = at.state
    return with_state(at, (row, (*walker[:-1], np.random.default_rng(stream).bit_generator.state)))


def nudged(at: Alarm, stream: list[int]) -> Alarm:
    """The same alarm state with the pelvis velocity moved by NUDGE in a random horizontal direction."""
    at.run.load(at.state)
    angle = np.random.default_rng(stream).uniform(0, 2 * np.pi)
    at.run.walker.data.qvel[:2] += NUDGE * np.array([np.cos(angle), np.sin(angle)])
    return with_state(at, at.run.save())


def push(task: tuple[str, float, int]) -> dict[str, Any]:
    """K replays of every response from one push's alarm state: 1 = fell."""
    robot, strength, seed = task
    responses = arms(robot)
    walker = worker["walker"]
    at = alarm(walker, worker["gyro"], seed, strength)
    if at is None:
        return {"seed": seed, "alarm": None}
    row: dict[str, Any] = {"seed": seed, "alarm": at.row}
    for name, (choice, move) in responses.items():
        row[name] = [int(respond(renoised(at, [seed, 2, k]), choice, move) is not None) for k in range(K)]
    walker.noise = 0
    try:
        row["physics"] = [int(respond(nudged(at, [seed, 3, k]), responses["knob"][0]) is not None) for k in range(K)]
    finally:
        walker.noise = 1
    return row


def bootstrap(values: np.ndarray, stat: Any, rng: np.random.Generator, n: int = 2000) -> list[float]:
    """Percentile 95% interval of stat over pushes resampled with replacement."""
    draws = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
    return np.quantile(draws, [0.025, 0.975]).round(4).tolist()


def spread(outcomes: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """outcomes [push, replay]: the fall rate, the coin-flip share, the chance two replays disagree, and its share of all variance."""
    p = outcomes.mean(1)
    flip = lambda x: float(np.mean(2 * x.mean(1) * (1 - x.mean(1)) * K / (K - 1)))  # noqa: E731
    coin = lambda x: float(np.mean(at_least(x.mean(1), 0.1) & at_least(0.9, x.mean(1))))  # noqa: E731
    rate = float(p.mean())
    return {"fall_rate": round(rate, 4), "coin_flip_share": round(coin(outcomes), 4), "coin_flip_ci95": bootstrap(outcomes, coin, rng),
            "flip_chance": round(flip(outcomes), 4), "flip_ci95": bootstrap(outcomes, flip, rng),
            "irreducible_share": round(flip(outcomes) / 2 / (rate * (1 - rate)), 4) if 0 < rate < 1 else None,
            "never_fell": int(np.sum(p == 0)), "always_fell": int(np.sum(p == 1))}


def headroom(rows: list[dict[str, Any]], names: list[str], rng: np.random.Generator) -> dict[str, Any]:
    """Falls per push for the best single response, the best response per push given its true fall chances (chosen on one half of the
    replays, scored on the other), and hindsight from one replay of each (the oracle earlier stages reported); luck = the share of
    hindsight's gain over the best single response that the true per-push choice does not reach."""
    x = np.array([[r[n] for n in names] for r in rows], float)              # [push, response, replay]
    half = K // 2

    def parts(x: np.ndarray) -> tuple[float, float, float]:
        best = float(x.mean(2).mean(0).min())
        a, b = x[:, :, :half].mean(2), x[:, :, half:].mean(2)
        pick = lambda fit, score: np.take_along_axis(score, fit.argmin(1)[:, None], 1).mean()  # noqa: E731
        oracle = float((pick(a, b) + pick(b, a)) / 2)
        hindsight = float(x.min(1).mean())
        return best, oracle, hindsight

    def luck(x: np.ndarray) -> float:
        best, oracle, hindsight = parts(x)
        return (oracle - hindsight) / (best - hindsight) if best > hindsight else float("nan")

    best, oracle, hindsight = parts(x)
    draws = [luck(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
    return {"responses": names, "best_single": round(best, 4), "true_per_push": round(oracle, 4), "hindsight": round(hindsight, 4),
            "luck_share": round(luck(x), 4), "luck_ci95": np.nanquantile(draws, [0.025, 0.975]).round(4).tolist()}


def analysed(rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for robot, by_strength in rows.items():
        names = ["nothing", "knob"] + (["moves"] if robot == "h1" else [])
        out[robot] = {}
        for strength, cohort in by_strength.items():
            alarmed = [r for r in cohort if r["alarm"] is not None]
            rng = np.random.default_rng(0)
            out[robot][strength] = {"pushes": len(cohort), "alarmed": len(alarmed)} | {
                name: spread(np.array([r[name] for r in alarmed]), rng) for name in names + ["physics"]} | {"headroom": headroom(alarmed, names, rng)}
    return out | {"verdicts": verdicts(out)}


def verdicts(out: dict[str, Any]) -> dict[str, Any]:
    """CF1 per robot: at every strength where the knob response falls on 10-90% of pushes, the coin-flip share's lower 95% bound
    exceeds BOUND. CF2: at the H1's test strength (1.5) hindsight's luck share has a lower 95% bound above one half. CF3 (H1, 1.5):
    with exact sensors and a nudge, the coin-flip share is at least half the noisy one and its lower bound exceeds 0.05."""
    cf1 = {}
    for robot, by_strength in out.items():
        qualifying = {s: v["knob"]["coin_flip_ci95"][0] for s, v in by_strength.items() if 0.1 <= v["knob"]["fall_rate"] <= 0.9}
        cf1[robot] = {"strengths": qualifying, "met": bool(qualifying) and all(lo > BOUND for lo in qualifying.values())}
    h1 = out.get("h1", {}).get("1.5")
    if h1 is None:
        return {"cf1": cf1}
    return {"cf1": cf1, "cf2": {"luck_ci95": h1["headroom"]["luck_ci95"], "met": h1["headroom"]["luck_ci95"][0] > 0.5},
            "cf3": {"physics": h1["physics"]["coin_flip_share"], "noise": h1["knob"]["coin_flip_share"],
                    "met": h1["physics"]["coin_flip_share"] >= h1["knob"]["coin_flip_share"] / 2 and h1["physics"]["coin_flip_ci95"][0] > 0.05}}


def run(workers: int) -> None:
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for robot in ("h1", "g1"):
        rows[robot] = {}
        for i, strength in enumerate(STRENGTHS):
            seeds = range(SEED[robot] + 1_000 * i, SEED[robot] + 1_000 * i + N)
            progress = Checkpoint(ROOT / f"{robot}-{strength}.json", {"robot": robot, "strength": strength, "seeds": [seeds[0], N], "k": K})
            rows[robot][str(strength)] = progress.collect_in("rows", [(robot, strength, s) for s in seeds], push, workers)
            print(robot, strength, flush=True)
    write_json(OUT, analysed(rows))
    write_trials(TRIALS, rows)
    print(read_json(OUT)["verdicts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
