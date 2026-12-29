"""Stage TR: does training on worn robots with the correction on help again, from another random start? Protocol in report/notes.md.

Stage TL's untold network is trained once more: other practice robots, other pushes, another critic. Both networks and Unitree's then walk on
new robots, all with Stage SC's stronger correction from the robot's own reading.

    python -m robot.repeated --workers 17
"""

import argparse
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import ageing_everyday as el
from robot import informed as tl
from robot import retrained as wr
from robot import simulated
from robot.checkpoint import Checkpoint, read_trials, write_json, write_trials
from robot.paths import RESULTS
from robot.stats import at_least

NAME, ROBOT = "repeated", "g1"
OUT, TRIALS = RESULTS / f"{NAME}.json", RESULTS / f"{NAME}-trials.json.gz"
BASE, PRACTICE, SEED = 580_000_000, 590_000_000, 1       # test robots and pushes; practice, as in Stage TL; the critic's start (Stage TL: 0)
ARMS = ("today", "first", "second")                      # Unitree's network, Stage TL's, the new one


def trained(torque: list[float], workers: int, first: int = PRACTICE, name: str = NAME, worn: bool = True) -> dict[str, Any]:
    """Stage TL's untold training with other random numbers, on worn robots or on the same ones before they wear."""
    n = len(torque)
    learner = wr.Learner(tl.widened(wr.shipped(ROBOT)[0], n), 11 + 5 * n, n, 3 * n + 10, SEED)
    settings = {"informed": False, "heat": [tl.HEAT, tl.CYCLE, tl.MOST], "friction": tl.FIRM, "push": el.PUSH, "carried": el.CARRIED[ROBOT], "seed": SEED} | ({} if worn else {"worn": False})
    return wr.train(ROBOT, torque, workers, simulated.ROOT, learner, partial(tl.tried, informed=False, worn=worn), first, name, settings, tl.ITERATIONS, tl.EPISODES)


def networks(weights: np.ndarray, gyro: float) -> dict[str, wr.Brain | None]:
    """Each arm's network and alarm, given the new one's."""
    before = read_trials(tl.TRIALS)
    return {"today": None, "first": (np.array(before["brains"]["untold"]["weights"], np.float32), before["gyro"]["untold"]), "second": (weights, gyro)}


def lived(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    """What a robot with this network reads of itself, corrected by its last reading."""
    base, brain, c, body, torque, share = task
    tl.use(ROBOT, brain)
    return el.lived((ROBOT, base, c, body, torque, "stronger", share), lambda _, loss, friction, share, torque: tl.correcting(loss, friction, share, torque, False))


def pushed(task: tuple[Any, ...]) -> list[int]:
    base, brain, condition, z = task
    tl.use(ROBOT, brain)
    return el.tried((ROBOT, base, condition, z))


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    interval, worn, new = ag.intervals(t["falls"]), slice(1, None), slice(0, 1)

    def gap(a: str, b: str, ages: slice) -> dict[str, Any]:
        return interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())

    out: dict[str, Any] = {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()},
                           "second_minus_today": gap("second", "today", worn), "first_minus_today": gap("first", "today", worn), "second_minus_first": gap("second", "first", worn),
                           "second_minus_today_new": gap("second", "today", new),
                           "quiet_walks": {"fell": int(sum(x["fell"] for x in t["walks"])), "error": round(float(np.mean([x["error"] for x in t["walks"]])), 4)},
                           "training": {"kept": t["brain"]["iteration"], "validation": [[h["iteration"], h["validation"], h["falls"]] for h in t["brain"]["history"] if "validation" in h]}}
    out["verdicts"] = {"tr1": out["second_minus_today"]["ci95_with_pushes"][1] < 0, "tr2": out["first_minus_today"]["ci95_with_pushes"][1] < 0,
                       "tr3": bool(at_least(0.05, out["second_minus_today_new"]["value"]))}
    return out


def tested(name: str, base: int, brain: dict[str, Any], arms: Callable[[np.ndarray, float], dict[str, wr.Brain | None]], torque: list[float], workers: int) -> dict[str, Any]:
    """The trials of every arm on the new robots of `base`: they read themselves and are pushed."""
    share, rng = tl.mistakes(ROBOT)[0], np.random.default_rng([base, 1])
    bodies = [ag.life(rng, ROBOT, torque, base + c) for c in range(ag.ROBOTS)]
    kept = Checkpoint(simulated.ROOT / f"{name}.json", {"bodies": bodies, "torque": torque, "share": share, "weights": brain["weights"], "pushes": ag.PUSHES})
    weights = np.array(brain["weights"], np.float32)
    walks = kept.collect_in("walks", [(ROBOT, (weights, 0.0), PRACTICE + 6_000_000 + j) for j in range(wr.WALKS)], partial(wr.strolled, use=tl.use), workers)
    gyro = wr.calibrated(walks)
    minds = arms(weights, gyro)
    rows = kept.collect_in("lives", [(base, mind, c, b, torque, share) for mind in minds.values() for c, b in enumerate(bodies)], lived, workers)
    lives = {arm: rows[i * len(bodies) : (i + 1) * len(bodies)] for i, arm in enumerate(minds)}
    print("checks done", flush=True)
    tasks = [(base, minds[arm], el.day(ROBOT, base, c, b, torque, 100 + k, age), tl.correcting(*tl.reading(lives[arm], [], "own", c, age), share, torque, False))  # type: ignore[misc]
             for arm in minds for c, b in enumerate(bodies) for k, age in enumerate(el.PUSHED)]
    falls = np.array(kept.collect_in("pushes", tasks, pushed, workers)).reshape(len(minds), len(bodies), len(el.PUSHED), ag.PUSHES)
    return {"torque": torque, "bodies": bodies, "share": share, "brain": brain, "gyro": gyro, "walks": walks, "lives": lives, "falls": dict(zip(minds, falls.tolist(), strict=True))}


def run(workers: int) -> None:
    torque = simulated.quiet_torques(ROBOT)
    trials = tested(NAME, BASE, trained(torque, workers), networks, torque, workers)
    write_trials(TRIALS, trials)
    write_json(OUT, analysed(trials))
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
