"""Stage TL: does a walking controller fall less if it is told which of its joints are worn? Protocol in report/notes.md.

Unitree's network gets 24 more inputs, each leg joint's lost strength and friction as the robot reads them, and is trained further with PPO on
worn robots in everyday life with realistic motors. A second network is trained the same way with zeros there. Both walk with Stage SC's
stronger correction. Practice robots are told readings with the errors that Stage SC's robots really made. Practice is in MuJoCo, the test in PhysX.

    python -m robot.informed --workers 17
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any

import mujoco
import numpy as np
import torch

from robot import ageing as ag
from robot import ageing_calendar as cal
from robot import ageing_everyday as el
from robot import ageing_motors as am
from robot import ageing_stronger as sc
from robot import retrained as wr
from robot import simulated
from robot.checkpoint import Checkpoint, read_trials, write_json, write_trials
from robot.core import HORIZON, knob, tracking_error
from robot.motors import Motors
from robot.paths import RESULTS
from robot.stats import at_least
from robot.walker import Episode, fallen

NAME, ROBOT = "informed", "g1"
OUT, TRIALS = RESULTS / f"{NAME}.json", RESULTS / f"{NAME}-trials.json.gz"
BASE, PRACTICE = 560_000_000, 570_000_000           # test: robots +0, pushes +10,000, quiet walks from +100,000; practice: as in Stage WR
ITERATIONS, EPISODES = 120, 960                     # rounds of practice, and practice robots in each
HEAT, CYCLE, MOST = 0.01, 40, 50.0                  # pay lost a row per squared quiet torque of the most loaded motor; rows it is averaged over; its cap
FIRM = (0.004, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)  # MuJoCo's dry friction, made to hold a stuck joint as PhysX does; as shipped it creeps
ARMS = {"none": ("shipped", "none", "none"), "today": ("shipped", "none", "own"),                                 # whose network, what it is told, what the correction is told
        "own": ("told", "own", "own"), "wrong leg": ("told", "swapped", "own"), "average": ("told", "average", "average"),
        "untold": ("untold", "none", "own"), "untold average": ("untold", "none", "average"), "untold none": ("untold", "none", "none")}
READERS = {"shipped": "today", "told": "own", "untold": "untold"}        # each network's robots read themselves once, in this arm
LEFT_RIGHT = [*range(6, 12), *range(6)]


class Told:
    """Unitree's network with 24 more inputs, in the place of the walker's own."""

    def __init__(self, weights: np.ndarray, joints: int) -> None:
        self.net, self.told = wr.Net(weights, 11 + 5 * joints, joints), np.zeros(2 * joints, np.float32)
        self.hidden_state, self.cell_state = torch.zeros(1, 1, 64), torch.zeros(1, 1, 64)

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out, (hidden, cell) = self.net.memory(torch.cat([obs, torch.from_numpy(self.told)[None]], 1)[None], (self.hidden_state, self.cell_state))
            self.hidden_state.copy_(hidden)
            self.cell_state.copy_(cell)
            return self.net.actor(out[0])


def widened(weights: np.ndarray, joints: int) -> np.ndarray:
    """Unitree's weights with zeros for the new inputs: at first the network ignores them."""
    old, new = wr.Net(weights, 11 + 3 * joints, joints), wr.Net(np.zeros(len(weights) + 4 * 64 * 2 * joints, np.float32), 11 + 5 * joints, joints)
    with torch.no_grad():
        for name, p in new.named_parameters():
            q = dict(old.named_parameters())[name]
            p[tuple(slice(n) for n in q.shape)] = q
    return torch.nn.utils.parameters_to_vector(new.parameters()).detach().numpy().copy()


def message(loss: Any, friction: Any, torque: list[float]) -> np.ndarray:
    """A reading as the network gets it."""
    return np.r_[np.array(loss) / am.WEAK, np.array(friction) / torque].astype(np.float32)


@dataclass
class Telling:
    """A robot's correction, which also tells its network `told`."""

    told: np.ndarray
    correction: Any

    def __call__(self, w: Any) -> None:
        if isinstance(w.policy, Told):
            w.policy.told = self.told
        if self.correction is not None:
            self.correction(w)


def use(robot: str, brain: wr.Brain | None) -> Any:
    """This process's robot walks with this widened network, told nothing yet. None: with Unitree's own."""
    walker = simulated.damaged(robot, {})
    own = simulated.worker.setdefault("unitree", {}).setdefault(robot, walker.policy)
    weights, gyro = brain or (None, wr.shipped(robot)[1])
    walker.policy = own if weights is None else Told(weights, walker.legs)
    simulated.worker["reflex"] = robot, knob(robot), gyro
    return walker


class Home:
    """MuJoCo in PhysX's place under the realistic motors: friction that they set anew at every step."""

    def brake(self, m: Any, friction: np.ndarray) -> None:
        self.friction = friction

    def advance(self, m: Any, d: Any) -> None:
        legs = slice(6, 6 + m.nu)
        own = m.dof_frictionloss[legs].copy()
        m.dof_frictionloss[legs] = self.friction if d.time else own
        mujoco.mj_step(m, d)  # type: ignore[attr-defined]
        m.dof_frictionloss[legs] = own


@lru_cache(maxsize=1)
def mistakes(robot: str) -> tuple[float, dict[float, np.ndarray]]:
    """The share of friction that load carries, and by age how far Stage SC's robots misread every joint: loss, and friction in quiet torques."""
    t = read_trials(sc.TRIALS)[robot]
    out = {}
    for k, age in enumerate(el.CHECKS):
        out[age] = np.array([np.r_[np.array(life[k]["loss"]) - age * np.array(b["wear"]["strength"]), np.array(life[k]["friction"]) / t["torque"] - age * np.array(b["wear"]["friction"])]
                             for b, life in zip(t["bodies"], t["lives"]["stronger"], strict=True)])
    return t["share"], out


def practised(robot: str, seed: int, torque: list[float], worn: bool = True) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """A practice robot on one of its days, pushed as in the test, and what it reads of itself: its wear OLD ago, misread as a real reading of
    about that age was. Not `worn`: the same robot on its first day."""
    rng = np.random.default_rng([seed, 2])
    body, age = ag.life(rng, robot, torque, seed), float(rng.uniform(*wr.AGES)) * worn
    then, errors = max(age - el.OLD, 0.0), mistakes(robot)[1]
    nearest = errors[min(errors, key=lambda a: abs(a - then))]
    loss, friction = np.split(then * np.r_[body["wear"]["strength"], body["wear"]["friction"]] + nearest[rng.integers(len(nearest))], 2)
    condition = wr.at_home(ag.aged(body, age, torque, rng)) | {"carried": [float(rng.uniform(0, el.CARRIED[robot])), rng.uniform(*el.PLACE).tolist()], "push": float(rng.uniform(*el.PUSH))}
    return condition, loss, friction * torque


def tried(task: tuple[str, wr.Brain, np.ndarray | None, list[int], list[float]], informed: bool, worn: bool = True) -> list[Any]:
    """Practice episodes, as in Stage WR, with realistic motors, a load, a correction and, for the informed network, its reading."""
    robot, brain, std, seeds, torque = task
    out: list[Any] = []
    for seed in seeds:
        (condition, loss, friction), walker = practised(robot, seed, torque, worn), use(robot, brain)
        simulated.damaged(robot, condition)
        walker.advance = Motors(Home(), robot, torque)
        m, joints = walker.model, slice(6, 6 + walker.legs)
        soft = m.dof_solref[joints].copy(), m.dof_solimp[joints].copy()
        m.dof_solref[joints], m.dof_solimp[joints] = FIRM
        n, policy, told = walker.legs, walker.policy, message(loss, friction, torque) * informed
        policy.told, walker.observer = told, am.correction("stronger", loss.tolist(), friction.tolist(), mistakes(robot)[0], torque)
        faults = {k: np.array([f[v] for f in condition["faults"] if f["kind"] == k]) for k, v in (("strength", "level"), ("friction", "friction_nm"))}
        own = np.r_[faults["strength"], faults["friction"] / torque, condition["benign"]["floor"], condition["carried"][0]]
        if std is not None:
            walker.policy = wr.Sampled(policy, std, np.random.default_rng([seed, 5]))
        paid, truth, upright, load = [], [], True, np.zeros(n)
        try:
            run = Episode(walker, seed, condition["push"])
            command, d = walker.cmd.copy(), walker.data
            for row in wr.reflexed(run, brain[1]):
                upright = not fallen(row["height"], row["tilt"], walker.fall_height)
                load += ((d.ctrl[:n] / torque) ** 2 - load) / CYCLE
                paid.append((0.5 * (1 + np.exp(-tracking_error(walker, command) ** 2 / wr.TRACKING)) - HEAT * min(load.max(), MOST)) / HORIZON if upright else 0.0)
                if not upright:
                    break
                if std is not None:
                    truth.append(np.r_[d.xmat[1].reshape(3, 3).T @ d.qvel[:3], d.qpos[2], row["tilt"], walker.stiffness, run.row / HORIZON, np.clip((run.row - run.at) / 50, -1, 3), own, load / 10])
            seen = walker.policy
        finally:
            walker.policy, walker.observer = policy, None
            m.dof_solref[joints], m.dof_solimp[joints] = soft
        paid[-1] += upright
        if std is None:
            out.append((float(np.sum(paid)), int(not upright)))
            continue
        rows = len(paid) - 1
        obs, mean, action = (np.array(x, np.float32)[:rows] for x in zip(*seen.seen, strict=True))
        out.append({"obs": np.c_[obs, np.tile(told, (rows, 1))], "mean": mean, "action": action, "truth": np.array(truth, np.float32)[:rows], "paid": np.array(paid[1:], np.float32),
                    "memory": np.array(seen.memory, np.float32)[: -(-rows // wr.CHUNK)], "score": float(np.sum(paid)), "fell": int(not upright)})
    return out


def trained(robot: str, informed: bool, torque: list[float], workers: int) -> dict[str, Any]:
    joints = len(torque)
    learner = wr.Learner(widened(wr.shipped(robot)[0], joints), 11 + 5 * joints, joints, 3 * joints + 10)
    settings = {"informed": informed, "heat": [HEAT, CYCLE, MOST], "friction": FIRM, "push": el.PUSH, "carried": el.CARRIED[robot]}
    return wr.train(robot, torque, workers, simulated.ROOT, learner, partial(tried, informed=informed), PRACTICE, f"{NAME}-{'told' if informed else 'untold'}", settings, ITERATIONS, EPISODES)


def correcting(loss: Any, friction: Any, share: float, torque: list[float], informed: bool) -> Telling:
    return Telling(message(loss, friction, torque) * informed, am.correction("stronger", loss, friction, share, torque))


def lived(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    """What a robot with this network reads of itself, told its last reading and corrected by it."""
    robot, brain, informed, c, body, torque, share = task
    use(robot, brain)

    def correct(_: str, loss: Any, friction: Any, share: float, torque: list[float]) -> Telling:
        return correcting(loss, friction, share, torque, informed)

    return el.lived((robot, BASE, c, body, torque, "stronger", share), correct)


def pushed(task: tuple[Any, ...]) -> list[int]:
    robot, brain, condition, z = task
    use(robot, brain)
    return el.tried((robot, BASE, condition, z))


def reading(lives: list[Any], fleet: list[Any], whose: str, c: int, age: float) -> tuple[np.ndarray, np.ndarray] | None:
    """What an arm is told at `age`, from a reading OLD ago: nothing, the robot's own, its own with left and right swapped, all robots' average."""
    if whose == "none":
        return None
    now = next(x for x in (fleet if whose == "average" else lives[c]) if x["age"] == max(age - el.OLD, 0.0))
    loss, friction = np.array(now["loss"]), np.array(now["friction"])
    return (loss[LEFT_RIGHT], friction[LEFT_RIGHT]) if whose == "swapped" else (loss, friction)


def told(arm: str, lives: list[Any], fleet: list[Any], c: int, age: float, share: float, torque: list[float]) -> Telling:
    _, brain, motors = ARMS[arm]
    heard, helped = (reading(lives, fleet, whose, c, age) for whose in (brain, motors))
    correction = None if helped is None else am.correction("stronger", helped[0].tolist(), helped[1].tolist(), share, torque)
    return Telling(np.zeros(2 * len(torque), np.float32) if heard is None else message(*heard, torque), correction)


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    interval, worn, new = ag.intervals(t["falls"]), slice(1, None), slice(0, 1)

    def gap(b: str, ages: slice, a: str = "own") -> dict[str, Any]:
        return interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())

    out: dict[str, Any] = {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()},
                           "own_minus": {arm: gap(arm, worn) for arm in ARMS if arm != "own"}, "own_minus_today_new": gap("today", new), "untold_minus_today": gap("today", worn, "untold"),
                           "hottest_motor": {arm: round(float(np.median(sc.hottest(t, arm))), 4) for arm in t["lives"]},
                           "walks_fell": {arm: np.sum([[x["fell"] for x in life] for life in lives], 0).tolist() for arm, lives in t["lives"].items()},
                           "quiet_walks": {k: {"fell": int(sum(x["fell"] for x in v)), "error": round(float(np.mean([x["error"] for x in v])), 4)} for k, v in t["walks"].items()},
                           "training": {k: {"kept": b["iteration"], "validation": [[h["iteration"], h["validation"], h["falls"]] for h in b["history"] if "validation" in h]} for k, b in t["brains"].items()}}
    high = {arm: x["ci95_with_pushes"][1] for arm, x in out["own_minus"].items()}
    out["verdicts"] = {"tl1": out["untold_minus_today"]["ci95_with_pushes"][1] < 0, "tl2": high["untold"] < 0, "tl3": max(high["average"], high["untold average"]) < 0, "tl4": high["wrong leg"] < 0,
                       "tl5": high["today"] < 0, "tl6": bool(at_least(0.05, out["own_minus_today_new"]["value"])), "tl7": out["hottest_motor"]["own"] <= out["hottest_motor"]["today"]}
    return out


def run(workers: int) -> None:
    torque, share = simulated.quiet_torques(ROBOT), mistakes(ROBOT)[0]
    brains = {name: trained(ROBOT, name == "told", torque, workers) for name in ("told", "untold")}
    rng = np.random.default_rng([BASE, 1])
    bodies = [ag.life(rng, ROBOT, torque, BASE + c) for c in range(ag.ROBOTS)]
    kept = Checkpoint(simulated.ROOT / f"{NAME}.json", {"bodies": bodies, "torque": torque, "share": share, "arms": ARMS, "weights": {k: b["weights"] for k, b in brains.items()}, "pushes": ag.PUSHES})
    minds: dict[str, wr.Brain | None] = {"shipped": None}
    walks = {}
    for i, (name, b) in enumerate(brains.items()):
        weights = np.array(b["weights"], np.float32)
        walks[name] = kept.collect_in(f"walks {name}", [(ROBOT, (weights, 0.0), PRACTICE + 6_000_000 + 1000 * i + j) for j in range(wr.WALKS)], partial(wr.strolled, use=use), workers)
        minds[name] = weights, wr.calibrated(walks[name])
    rows = kept.collect_in("lives", [(ROBOT, minds[name], name == "told", c, b, torque, share) for name in READERS for c, b in enumerate(bodies)], lived, workers)
    lives = {arm: rows[i * len(bodies) : (i + 1) * len(bodies)] for i, arm in enumerate(READERS.values())}
    fleet = {arm: cal.average(x) for arm, x in lives.items()}
    print("checks done", flush=True)
    tasks = [(ROBOT, minds[ARMS[arm][0]], el.day(ROBOT, BASE, c, b, torque, 100 + k, age), told(arm, lives[mine], fleet[mine], c, age, share, torque))
             for arm in ARMS for mine in (READERS[ARMS[arm][0]],) for c, b in enumerate(bodies) for k, age in enumerate(el.PUSHED)]
    falls = np.array(kept.collect_in("pushes", tasks, pushed, workers)).reshape(len(ARMS), len(bodies), len(el.PUSHED), ag.PUSHES)
    trials = {"torque": torque, "bodies": bodies, "share": share, "brains": brains, "gyro": {k: m[1] for k, m in minds.items() if m}, "walks": walks, "lives": lives, "falls": dict(zip(ARMS, falls.tolist(), strict=True))}
    write_trials(TRIALS, trials)
    write_json(OUT, analysed(trials))
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
