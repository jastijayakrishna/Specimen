"""Stage RM: does correcting its own wear still help a robot with realistic motors? Protocol in report/notes.md.

The repaired robot knows that friction grows with load: it reads its wear so, counts the friction that its own extra torque causes, and drives
worn joints a little harder. The share of friction that the load carries is found on the fleet's first walks, when new.

    python -m robot.ageing_motors --workers 13
"""

import argparse
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import motors, simulated
from robot.checkpoint import Checkpoint, write_json, write_trials
from robot.core import HORIZON
from robot.paths import RESULTS
from robot.stats import at_least
from robot.walker import DECIMATION

OUT, TRIALS = RESULTS / "ageing-motors.json", RESULTS / "ageing-motors-trials.json.gz"
BASE = {"h1": 500_000_000, "g1": 510_000_000}       # robots +0; pushes +10,000; quiet walks from +100,000
ARMS = ("reflex", "self", "repaired")               # uncorrected; the published reader and correction; the repaired ones
SHARES = np.linspace(0, 1, 21)
BOOST, MORE, WEAK, FLOOR = 0.15, 0.5, 0.2, 0.3      # extra torque, repaired and stronger, for losing WEAK of the strength or gaining one quiet torque of friction; least share of a torque taken to pass friction
NOISE = np.random.default_rng(400_900_000).uniform(-motors.NOISE, motors.NOISE, (HORIZON * DECIMATION, 12))


@dataclass(frozen=True)
class Repaired(ag.Correction):
    """The torque that is left after wear and after the friction which that torque itself causes."""

    share: float
    quiet: tuple[float, ...]

    def harder(self, loss: np.ndarray, friction: np.ndarray) -> Any:
        """How much harder than when new each joint is driven."""
        return 1 + BOOST * np.clip(loss / WEAK + friction / self.quiet, 0, 1)

    def act(self, w: Any, speed: np.ndarray) -> None:
        n = w.legs
        u, limit, loss, friction = w.data.ctrl[:n], w.torque_limit[1 : n + 1], np.maximum(self.loss, 0), np.maximum(self.friction, 0)
        asked = u * self.harder(loss, friction)
        way = ag.direction(speed, asked, friction)
        needed = asked + way * (1 - self.share) * friction
        needed = needed / np.maximum(1 - self.share * friction / self.quiet * way * np.sign(needed), FLOOR)
        u[:] = np.clip(needed / np.clip(1 - loss, ag.WEAKEST, 1), limit[:, 0], limit[:, 1])


@dataclass(frozen=True)
class Stronger(Repaired):
    """Drives every joint harder, by the average wear of all."""

    def harder(self, loss: np.ndarray, friction: np.ndarray) -> Any:
        return 1 + MORE * np.mean(loss / WEAK + friction / self.quiet)


@dataclass
class Late:
    """A correction that gets the joints' speeds late and noisy."""

    correction: ag.Correction
    past: list[np.ndarray] = field(default_factory=list)

    def __call__(self, w: Any) -> None:
        k = round(w.data.time / w.model.opt.timestep)
        self.past = [*(self.past[-motors.LATE :] if k else []), w.data.qvel[6 : 6 + w.legs] + NOISE[k % len(NOISE), : w.legs]]
        self.correction.act(w, self.past[0])


def aged(body: dict[str, Any], age: float, torque: list[float], warmth: list[int]) -> dict[str, Any]:
    return ag.aged(body, age, torque, np.random.default_rng(warmth)) | {"motors": True}


def misfit(x: dict[str, Any]) -> list[float]:
    """How badly each share of friction carried by load explains a new robot's walks: the log residuals of all joints."""
    out = np.zeros(len(SHARES))
    for j in range(x["way"].shape[1]):
        move = x["free"][:, j] & (np.abs(x["way"][:, j]) >= ag.MOVING)
        asked, way, y = x["asked"][move, j], x["way"][move, j], x["missing"][move, j]
        for i, share in enumerate(SHARES if len(y) >= 10 else ()):
            a = np.c_[-asked, -way * ag.grown(asked, share), np.ones(len(y))]
            out[i] += len(y) * np.log(np.mean((y - a @ np.linalg.solve(a.T @ a + 1e-3 * np.eye(3), a.T @ y)) ** 2))
    return out.tolist()


def walked(robot: str, c: int, body: dict[str, Any], torque: list[float], k: int, age: float, walks: int, correction: Any) -> dict[str, Any]:
    """What check number k tells robot c."""
    seeds = [BASE[robot] + 100_000 + 1000 * c + 20 * k + i for i in range(walks)]
    return ag.felt(robot, aged(body, age, torque, [BASE[robot], c, k]), correction, seeds, torque)


def first(task: tuple[str, int, dict[str, Any], list[float]]) -> list[float]:
    return misfit(walked(*task, 0, 0.0, ag.FIRST, None))


def correction(arm: str, loss: Any, friction: Any, share: float, torque: list[float]) -> Late | None:
    if arm == "reflex":
        return None
    if arm == "self":
        return Late(ag.Correction(tuple(loss), tuple(friction)))
    return Late((Stronger if arm == "stronger" else Repaired)(tuple(loss), tuple(friction), share, tuple(torque)))


def lived(task: tuple[str, int, dict[str, Any], list[float], str, float]) -> list[dict[str, Any]]:
    """What a robot reads of its wear when new and at each check, correcting itself in between."""
    robot, c, body, torque, arm, share = task
    who = robot, c, body, torque
    read = partial(ag.read, share=0.0 if arm == "self" else share)
    new = read(walked(*who, 0, 0.0, ag.FIRST, None), None, None)
    x = walked(*who, 1, 0.0, ag.EACH, None)
    now = read(x, new, new)
    out: list[dict[str, Any]] = []
    for k, age in enumerate((0.0, *ag.CHECKS)):
        if out:
            x = walked(*who, 1 + k, age, ag.EACH, correction(arm, out[-1]["loss"], out[-1]["friction"], share, torque))
            now = read(x, new, now)
        z = ag.corrected(new, now, torque)
        out.append({"age": age, "loss": z.loss, "friction": z.friction, "fell": x["fell"]})
    return out


def tried(task: tuple[str, dict[str, Any], Late | None]) -> list[int]:
    robot, condition, z = task
    return [ag.pushed((robot, condition, z, True, BASE[robot] + 10_000 + i))[0] for i in range(ag.PUSHES)]


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    """Fall rates by arm and age, the falls the corrections take away, how well the robots read, and the verdicts."""
    interval, worn, new = ag.intervals(t["falls"]), slice(1, None), slice(0, 1)

    def gap(a: str, b: str, ages: slice) -> dict[str, Any]:
        return interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())

    out: dict[str, Any] = {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()}, "share": t["share"],
                           "removed": {arm: interval(ag.removed(arm)) for arm in ARMS[1:]}, "repaired_minus_self": gap("repaired", "self", worn)}
    out |= {f"{arm}_minus_reflex": gap(arm, "reflex", worn) for arm in ARMS[1:]} | {f"{arm}_minus_reflex_new": gap(arm, "reflex", new) for arm in ARMS[1:]}
    true = {k: np.array([b["wear"][k] for b in t["bodies"]]) for k in ("strength", "friction")}
    for arm, lives in t["lives"].items():
        out[f"checks_{arm}"] = [{"age": age, "loss_rmse": round(float(np.sqrt(np.mean((np.array([x[k]["loss"] for x in lives]) - age * true["strength"]) ** 2))), 4),
                                 "friction_rmse": round(float(np.sqrt(np.mean((np.array([x[k]["friction"] for x in lives]) / t["torque"] - age * true["friction"]) ** 2))), 4),
                                 "walks_fell": sum(x[k]["fell"] for x in lives)} for k, age in enumerate((0.0, *ag.CHECKS))]
    out["verdicts"] = {"rm1": out["repaired_minus_reflex"]["ci95_with_pushes"][1] < 0, "rm2": bool(at_least(out["removed"]["repaired"]["value"], 0.5)),
                       "rm3": bool(at_least(0.05, out["repaired_minus_reflex_new"]["value"])), "rm4": out["repaired_minus_self"]["ci95_with_pushes"][1] < 0}
    return out


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("g1", "h1"):
        torque, rng, ages = simulated.quiet_torques(robot), np.random.default_rng([BASE[robot], 1]), (0.0, *ag.PUSHED)
        bodies = [ag.life(rng, robot, torque, BASE[robot] + c) for c in range(ag.ROBOTS)]
        kept = Checkpoint(simulated.ROOT / f"ageing-motors-{robot}.json", {"robot": robot, "bodies": bodies, "torque": torque, "checks": ag.CHECKS, "pushed": ag.PUSHED, "pushes": ag.PUSHES})
        who = [(robot, c, b, torque) for c, b in enumerate(bodies)]
        share = round(float(SHARES[np.sum(kept.collect_in("first", who, first, workers), 0).argmin()]), 2)
        rows = kept.collect_in("lives", [(*w, arm, share) for arm in ARMS[1:] for w in who], lived, workers)
        lives = {arm: rows[i * len(who) : (i + 1) * len(who)] for i, arm in enumerate(ARMS[1:])}
        print(robot, "load carries", share, "of friction; checks done", flush=True)
        tasks = []
        for arm in ARMS:
            for c, b in enumerate(bodies):
                for k, age in enumerate(ages):
                    now = next(x for x in lives[arm][c] if x["age"] == age) if arm != "reflex" else {"loss": (), "friction": ()}
                    tasks.append((robot, aged(b, age, torque, [BASE[robot], c, 100 + k]), correction(arm, now["loss"], now["friction"], share, torque)))
        falls = np.array(kept.collect_in("pushes", tasks, tried, workers)).reshape(len(ARMS), len(bodies), len(ages), ag.PUSHES)
        trials[robot] = {"torque": torque, "bodies": bodies, "share": share, "lives": lives, "falls": dict(zip(ARMS, falls.tolist(), strict=True))}
        result[robot] = analysed(trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, "done", flush=True)
    write_json(OUT, result | {"verdicts": {v: all(r["verdicts"][v] for r in result.values()) for v in result["g1"]["verdicts"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=13)
    run(parser.parse_args().workers)
