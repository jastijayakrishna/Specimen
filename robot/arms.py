"""Stage AM: can healthy arms make up for worn legs? Protocol in report/notes.md.

G1s with their arms freed wear out in PhysX. When the recovery reflex starts, the arms stay still, go straight out to the sides, or follow a
small network: the one Stage W trained on healthy robots, or the same one trained further here on worn robots, in MuJoCo.

    python -m robot.arms --workers 17
"""

import argparse
import pickle
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata

from robot import ageing as ag
from robot import ageing_worlds as aw
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, start_worker, write_json, write_trials
from robot.core import HORIZON, MOVE_LIMIT, MOVE_ROWS, build_episode, knob, offset, realistic_walker, steps, to_alarm
from robot.paths import RESULTS
from robot.walker import CTRL_HZ, Walker, fallen

OUT, TRIALS = RESULTS / "arms.json", RESULTS / "arms-trials.json.gz"
HEALTHY = RESULTS / "arm-moves.json"                       # Stage W's network, trained on healthy G1s
BASE, PRACTICE = 210_000_000, 220_000_000                  # robots + 0; pushes + 10,000 + 100 per robot; quiet walks + 100,000
ROBOTS, PUSHES = 32, aw.PUSHES
ARM_LIMIT, OUTWARD = 1.5, np.array([0, 1, 0, 0, 0, -1, 0, 0], float)       # rad from rest; shoulder pitch, roll, yaw and elbow, left then right
OPEN = 1.2                                                 # rad: how far out the arms go when nothing is learned
CASES, VALIDATION, AGES = 800, 200, (0.5, 1.5)             # practice robots, one push each; the first ones validate; their ages
POPULATION, BATCH, GENERATIONS, CHECK, SIGMA, RATE = 48, 60, 80, 10, 0.05, 0.03       # Stage W's evolution strategy
SWING, STRIDE = 0.2, 0.8                                   # rad and s: arms swung with the gait in quiet walking
STATES, ARMS = ("new", "worn", "corrected"), ("still", "out", "healthy", "trained")

Move = Callable[[Walker, dict[str, Any], int], None]


@dataclass(frozen=True)
class Learned:
    """The arms go where the network says for 1.5 s after the alarm, then back to rest."""

    layers: tuple[np.ndarray, ...]

    def __call__(self, w: Walker, row: dict[str, Any], k: int) -> None:
        w.arm_target = offset(list(self.layers), row, w, k + 1) * ARM_LIMIT / MOVE_LIMIT if k < MOVE_ROWS else np.zeros(w.model.nu - w.legs)


@dataclass(frozen=True)
class Out:
    """Both arms straight out to the sides for 1.5 s after the alarm: nothing learned, nothing sensed."""

    angle: float = OPEN

    def __call__(self, w: Walker, row: dict[str, Any], k: int) -> None:
        w.arm_target = OUTWARD * self.angle * (k < MOVE_ROWS)


def network(theta: Any, legs: int = 12, arms: int = 8, hidden: int = 16) -> Learned:
    shapes = [(hidden, 2 * legs + 12), (hidden,), (arms, hidden), (arms,)]
    parts = np.split(np.asarray(theta, float), np.cumsum([int(np.prod(s)) for s in shapes]))
    return Learned(tuple(p.reshape(s) for p, s in zip(parts, shapes, strict=False)))


def case(task: tuple[dict[str, Any], int]) -> bytes | None:
    """A practice push of a worn robot, stopped at its alarm; None if it falls first or never alarms."""
    condition, seed = task
    at = to_alarm(build_episode(st.damaged("g1", condition), seed, st.STRENGTH, True), realistic_walker("g1")[1])[0]
    return None if at is None else pickle.dumps((condition, seed, at.state, at.felt, at.command, at.row))


def score(at: bytes, move: Move) -> float:
    """1 for staying up, and half the share of the rest of the run survived."""
    condition, seed, saved, felt, command, row = pickle.loads(at)
    run = build_episode(st.damaged("g1", condition), seed, st.STRENGTH, True)
    run.load(saved)
    for k, r in enumerate(steps(run, knob("g1"), felt, command, HORIZON - run.row)):
        if fallen(r["height"], r["tilt"], run.walker.fall_height):
            return 0.5 * (k + 1) / (HORIZON - row - 1)
        move(run.walker, r, k)
    return 1.5


practice: list[bytes] = []


def ready(cases: list[bytes]) -> None:
    start_worker()
    practice[:] = cases


def scored(task: tuple[list[np.ndarray], list[int]]) -> list[list[float]]:
    return [[score(practice[i], network(theta)) for i in task[1]] for theta in task[0]]


def train(kept: Checkpoint, torque: list[float], workers: int) -> list[float]:
    """Antithetic evolution strategies from Stage W's network, on worn robots that do not correct themselves; the best-validated one is kept."""
    rng = np.random.default_rng([PRACTICE, 1])
    tasks = []
    for c in range(CASES):
        worn = ag.aged(free(ag.life(rng, "g1", torque, PRACTICE + c)), float(rng.uniform(*AGES)), torque, rng)
        tasks.append(({k: v for k, v in worn.items() if k != "engine"} | {"faults": [f for f in worn["faults"] if f["kind"] != "play"]}, PRACTICE + 10_000 + c))        # MuJoCo has no gear play
    with ProcessPoolExecutor(workers, initializer=start_worker) as pool:
        cases = [x for x in pool.map(case, tasks) if x is not None]
    rng, theta, history = np.random.default_rng([PRACTICE, 2]), np.array(read_json(HEALTHY)["theta"]), kept.rows.setdefault("training", [])
    with ProcessPoolExecutor(workers, initializer=ready, initargs=(cases,)) as pool:
        if not history:
            history.append({"generation": -1, "theta": theta.tolist(), "validation": float(spread(pool, [theta], list(range(VALIDATION)))[0])})
        for g in range(GENERATIONS):
            batch, noise = rng.choice(np.arange(VALIDATION, len(cases)), BATCH, replace=False).tolist(), rng.normal(size=(POPULATION // 2, len(theta)))
            if g + 1 < len(history):                    # a resumed run draws what the saved generations drew
                continue
            theta = np.array(history[-1]["theta"])
            ranks = rankdata(spread(pool, [theta + SIGMA * e for e in noise] + [theta - SIGMA * e for e in noise], batch)) / (POPULATION - 1)
            theta = theta + RATE / (POPULATION * SIGMA) * ((ranks[: POPULATION // 2] - ranks[POPULATION // 2 :]) @ noise)
            row: dict[str, Any] = {"generation": g, "theta": theta.tolist()}
            if (g + 1) % CHECK == 0:
                row["validation"] = float(spread(pool, [theta], list(range(VALIDATION)))[0])
                print("generation", g, row["validation"], flush=True)
            history.append(row)
            kept.save()
    return max((h for h in history if "validation" in h), key=lambda h: h["validation"])["theta"]


def spread(pool: Executor, thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
    """Each network's mean score over the practice cases `ids`, in small tasks, so that fast cores do not wait for slow ones."""
    parts = [thetas[a : a + 6] for a in range(0, len(thetas), 6)]
    rows = pool.map(scored, [(part, [i]) for i in ids for part in parts])
    return np.mean([np.concatenate([next(rows) for _ in parts])[:, 0] for _ in ids], axis=0)


def free(body: dict[str, Any]) -> dict[str, Any]:
    return body | {"unit": body["unit"] | {"arms": True}}


def pushed(task: tuple[dict[str, Any], ag.Correction | None, Move | None, int]) -> list[int]:
    condition, correction, move, seed = task
    return [ag.pushed(("g1", condition, correction, True, seed + i), move)[0] for i in range(PUSHES)]


def applied(w: Walker) -> np.ndarray:
    """The torque every motor gives for what it is asked: less if it is weak, and never beyond its limit."""
    limit = w.torque_limit[1:]
    return np.clip(w.model.actuator_gainprm[:, 0] * w.data.ctrl, limit[:, 0], limit[:, 1])


def effort(task: tuple[dict[str, Any], float, int]) -> dict[str, float]:
    """Mean mechanical power (W) of the legs and the arms in a quiet walk after its first 2 s, with the arms swung by `swing` rad or held."""
    condition, swing, seed = task
    walker, power = st.damaged("g1", condition), []
    walker.observer = lambda w: power.append(np.abs(applied(w) * w.data.qvel[6:]))
    fell = False
    try:
        run = build_episode(walker, seed, None, True)
        for k in range(HORIZON):
            walker.arm_target = np.array([1, 0, 0, 0, -1, 0, 0, 0]) * swing * np.sin(2 * np.pi * k / CTRL_HZ / STRIDE)
            row = run.step(observe=False)
            fell = fell or fallen(row["height"], row["tilt"], walker.fall_height)
    finally:
        walker.observer = None
    p = np.mean(power[len(power) // 5 :], 0)
    return {"legs": round(float(p[: walker.legs].sum()), 3), "arms": round(float(p[walker.legs :].sum()), 3), "fell": int(fell)}


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    """Falls by the robot's state and what its arms do. Every robot has its own pushes, so the 95% intervals over robots cover their luck."""
    rate = {s: {a: np.array(f, float).mean(1) for a, f in x.items()} for s, x in t["falls"].items()}
    picks = np.random.default_rng(0).integers(0, ROBOTS, (ag.BOOT, ROBOTS))

    def interval(value: Callable[[Any], Any]) -> dict[str, Any]:
        return {"value": round(float(value(slice(None))), 6), "ci95": np.quantile([value(p) for p in picks], [0.025, 0.975]).round(6).tolist()}

    def gap(a: tuple[str, str], b: tuple[str, str]) -> dict[str, Any]:
        return interval(lambda p: (rate[a[0]][a[1]][p] - rate[b[0]][b[1]][p]).mean())

    new, worn = rate["new"]["still"], rate["worn"]["still"]
    out: dict[str, Any] = {
        "fall_rate": {s: {a: round(float(r.mean()), 6) for a, r in x.items()} for s, x in rate.items()},
        "arms_minus_still": {s: {a: gap((s, a), (s, "still")) for a in ARMS[1:]} for s in STATES},
        "removed": {f"{s}, {a}": interval(lambda p, s=s, a=a: 1 - (rate[s][a][p] - new[p]).mean() / (worn[p] - new[p]).mean()) for s in STATES[1:] for a in ARMS if (s, a) != ("worn", "still")},
        "learned_minus_out": {s: gap((s, "healthy"), (s, "out")) for s in STATES},
        "legs_minus_arms": {a: gap(("corrected", "still"), ("worn", a)) for a in ARMS[1:]},
        "help_when_corrected_minus_when_worn": {a: interval(lambda p, a=a: ((rate["corrected"]["still"] - rate["corrected"][a]) - (worn - rate["worn"][a]))[p].mean()) for a in ARMS[1:]},
        "effort": {k: {part: round(float(np.mean([x[part] for x in rows])), 3) for part in ("legs", "arms", "fell")} for k, rows in t["effort"].items()},
        "walks_fell": sum(x["self"][-1]["fell"] for x in t["lives"])}
    low = {"am1": out["arms_minus_still"]["corrected"]["healthy"], "am2": out["arms_minus_still"]["worn"]["trained"], "am3": out["legs_minus_arms"]["trained"], "am4": out["learned_minus_out"]["corrected"]}
    return out | {"verdicts": {k: v["ci95"][1] < 0 for k, v in low.items()}}


def run(workers: int) -> None:
    torque, rng = st.quiet_torques("g1"), np.random.default_rng([BASE, 1])
    bodies = [free(ag.life(rng, "g1", torque, BASE + c)) for c in range(ROBOTS)]
    kept = Checkpoint(st.ROOT / "arms.json", {"bodies": bodies, "pushes": PUSHES, "open": OPEN, "training": [CASES, VALIDATION, AGES, POPULATION, BATCH, GENERATIONS, SIGMA, RATE]})
    lives = kept.collect_in("lives", [("g1", c, b, torque, "mixed", BASE, {"self": 1.0}) for c, b in enumerate(bodies)], aw.lived, workers)
    print("lives done", flush=True)
    theta = train(kept, torque, workers)
    moves: dict[str, Move | None] = {"still": None, "out": Out(), "healthy": network(read_json(HEALTHY)["theta"]), "trained": network(theta)}
    tasks = []
    for c, (b, x) in enumerate(zip(bodies, lives, strict=True)):
        fresh, worn = (ag.aged(b, age, torque, np.random.default_rng([BASE, c, 100 + k])) for k, age in enumerate((0.0, 1.0)))
        own = ag.Correction(tuple(x["self"][-1]["loss"]), tuple(x["self"][-1]["friction"]))
        tasks += [(condition, z, moves[a], BASE + 10_000 + 100 * c) for condition, z in ((fresh, None), (worn, None), (worn, own)) for a in ARMS]
    rows = kept.collect_in("pushes", tasks, pushed, workers)
    walks = [(tasks[len(STATES) * len(ARMS) * c][0], swing, BASE + 200_000 + c) for swing in (0.0, SWING) for c in range(ROBOTS)]
    power = kept.collect_in("power", walks, effort, workers)
    trials = {"bodies": bodies, "lives": lives, "theta": theta, "validation": [[h["generation"], h["validation"]] for h in kept.rows["training"] if "validation" in h],
              "falls": {s: {a: rows[i * len(ARMS) + j :: len(STATES) * len(ARMS)] for j, a in enumerate(ARMS)} for i, s in enumerate(STATES)},
              "effort": {"held": power[:ROBOTS], "swung": power[ROBOTS:]}}
    write_trials(TRIALS, trials)
    write_json(OUT, analysed(trials))
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
