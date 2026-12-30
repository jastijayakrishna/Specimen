"""Stage AG: robots that wear out over their working lives, and correct for their own wear. Protocol in report/notes.md.

Each robot is its own PhysX unit whose leg joints all wear: motors weaken, joints stiffen, gears loosen. At every check it walks quietly and
reads its own wear. Friction pushes against the motion and a weak motor falls short in proportion to its effort, so each joint needs only
two numbers, found by least squares and tracked from check to check, always against the same robot when new. The robot then asks its motors
for what the wear takes away, and its recovery reflex works on top. Its MuJoCo twin, worn as read, is pushed to decide whether it may stay
in service.

    python -m robot.ageing --workers 17
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from robot import motors, sensing, simulated
from robot.checkpoint import Checkpoint, write_json, write_trials
from robot.core import HORIZON, GyroAlarm, knob, realistic_walker, steps
from robot.paths import RESULTS
from robot.stats import above, at_least, rho
from robot.walker import DECIMATION, Episode, fallen

OUT, TRIALS = RESULTS / "ageing.json", RESULTS / "ageing-trials.json.gz"
BASE = {"h1": 44_000_000, "g1": 45_000_000}       # robots +0; pushes +10,000; twins' pushes +20,000; quiet walks from +100,000
ROBOTS, PUSHES, TWIN_PUSHES, BOOT = 24, 48, 64, 2000
CHECKS, PUSHED = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5), (0.5, 1.0, 1.5)       # ages (1: design life) of the checks, and of the pushes
FIRST, EACH = 12, 4                               # quiet walks of 10 s when new, and at each check
ARMS = ("reflex", "average", "self", "perfect")   # all with the reflex; "alone", without it, is read off the same runs
UNIT = {"strength": 0.05, "friction": 0.1, "offset": 0.01, "floor": 0.2}    # how new robots differ: ± share, share of quiet torque, ± rad, ± share
WEAR = {"strength": (0.10, 0.5), "friction": (0.5, 2.0), "play": (0.005, 0.02)}      # by the design life, per joint: mean and most (share, quiet torques, rad)
WARMTH = {"strength": (0.95, 1.0), "friction": (0.8, 1.2)}       # what temperature does to every joint, drawn anew for each check and each age's pushes
FEED, SLOW, SPEED_NOISE = 0.7, 0.2, 0.02          # share of the added friction fed forward; rad/s below which its sign is blurred; the motors' speed noise
WEAKEST = 0.3                                     # no motor is taken for weaker than this
TURN, MOVING, STILL, HELD = 0.1, 0.3, 0.5, 0.95   # rad/s that counts as moving; mean direction above which a joint moves, below which it is still; quantile
WORN, NEW = slice(1, None), slice(0, 1)           # the pushed ages at which a robot is worn, and new
TRUST = 1.0                                       # how strongly a reading holds to the one before it, in samples of a joint at its quiet torque


def unit(rng: np.random.Generator, torque: list[float], seed: int) -> dict[str, Any]:
    """A new robot of its own: masses and inertias (drawn from `seed`), motor strengths, joint frictions, encoder zeros and the floor's grip."""
    n = len(torque)
    level, extra = rng.uniform(1 - UNIT["strength"], 1 + UNIT["strength"], n), rng.uniform(0, UNIT["friction"], n) * np.array(torque)
    zero, faults = rng.uniform(-UNIT["offset"], UNIT["offset"], n), []
    rng.choice(n, 2, replace=False)                 # unused; an earlier stage drew a damaged joint here, and without it every later robot would change
    for j in range(n):
        faults += [{"joint": j, "kind": "strength", "level": round(float(level[j]), 5)}, {"joint": j, "kind": "friction", "friction_nm": round(float(extra[j]), 5)},
                   {"joint": j, "kind": "offset", "level": round(float(zero[j]), 5)}]
    return {"kind": "healthy", "joint": None, "engine": "physx", "faults": faults, "benign": {"masses": seed, "floor": round(float(rng.uniform(1 - UNIT["floor"], 1 + UNIT["floor"])), 4)}}


def life(rng: np.random.Generator, robot: str, torque: list[float], seed: int) -> dict[str, Any]:
    """A new unit, and how much each of its joints wears by its design life: exponential, so most joints wear a little and a few a lot."""
    n = len(torque)
    return {"unit": unit(rng, torque, seed),
            "wear": {k: np.minimum(rng.exponential(mean, n), most).round(5).tolist() for k, (mean, most) in WEAR.items()}}


def aged(robot: dict[str, Any], age: float, torque: list[float], warmth: np.random.Generator) -> dict[str, Any]:
    """The robot at `age` (1: its design life), its wear grown in proportion, at a temperature of its own."""
    warm = {k: float(warmth.uniform(*v)) for k, v in WARMTH.items()}
    faults, wear = [], robot["wear"]
    for f in robot["unit"]["faults"]:
        j = f["joint"]
        if f["kind"] == "strength":
            f = f | {"level": f["level"] * max(1 - age * wear["strength"][j], 0.05) * warm["strength"]}
        elif f["kind"] == "friction":
            f = f | {"friction_nm": (f["friction_nm"] + age * wear["friction"][j] * torque[j]) * warm["friction"]}
        faults.append(f)
    return robot["unit"] | {"faults": faults + [{"joint": j, "kind": "play", "level": age * p} for j, p in enumerate(wear["play"]) if age * p > 0]}


@lru_cache(maxsize=2)
def speed_noise(joints: int) -> np.ndarray:
    return np.random.default_rng(0).uniform(-SPEED_NOISE, SPEED_NOISE, (HORIZON * DECIMATION, joints))


def direction(speed: np.ndarray, torque: np.ndarray, friction: np.ndarray) -> np.ndarray:
    """The way each joint is helped: the way it moves, or, if it is still, the way its motor pulls."""
    moving = np.tanh(speed / SLOW)
    return moving + (1 - np.abs(moving)) * np.tanh(torque / np.maximum(friction, 1e-9))


def grown(asked: np.ndarray, share: float) -> np.ndarray:
    """Friction over its size at the quiet torque, when the load carries `share` of it."""
    return 1 - share + share * np.abs(asked)


@dataclass(frozen=True)
class Correction:
    """Asks each motor for what its wear takes away: the added friction (N m), fed forward the way the joint moves, and more torque from a
    motor that has lost some, never beyond the current that gave its peak when new. Acts at every physics step on the motors' noisy speed."""

    loss: tuple[float, ...]
    friction: tuple[float, ...]

    def __call__(self, w: Any) -> None:
        noise = speed_noise(w.legs)
        self.act(w, w.data.qvel[6 : 6 + w.legs] + noise[round(w.data.time / w.model.opt.timestep) % len(noise)])

    @cached_property
    def wear(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lost strength and added friction, none below zero, and the strength that is left. Worked out once, not at every step."""
        loss = np.maximum(self.loss, 0)
        return loss, np.maximum(self.friction, 0), np.clip(1 - loss, WEAKEST, 1)

    def act(self, w: Any, speed: np.ndarray) -> None:
        """Change the torques asked, given the joints' speeds as felt."""
        u, limit, (_, added, left) = w.data.ctrl[: w.legs], w.torque_limit[1 : w.legs + 1], self.wear
        friction = FEED * added
        u[:] = motors.within((u + friction * direction(speed, u, friction)) / left, limit[:, 0], limit[:, 1])


def felt(robot: str, condition: dict[str, Any], correction: Correction | None, seeds: list[int], torque: list[float], points: Any = ()) -> dict[str, Any]:
    """What the robot's quiet walks tell each joint: the torque its motion needed less the torque it asked for, the torque it asked for (both
    over its quiet torque), the direction it moved in and whether the motor was below its limit, from noisy sensors and the maker's model.
    For each of `points` on the trunk, what a kg there would have asked too.
    Also how many walks fell, and the motors' mean squared torque: their heat."""
    walker = simulated.damaged(robot, condition)
    sensing.prepared(robot, walker)
    size = motors.NOISE if condition.get("motors") else SPEED_NOISE
    n, zeros, fell, heat, out = walker.legs, simulated.worker["default"] - walker.default, 0, [], []
    for seed in seeds:
        log: list[Any] = []

        def keep(w: Any, log: list[Any] = log) -> None:
            if correction is not None:
                correction(w)
            log.append((w.data.qpos[: 7 + n].copy(), w.data.qvel[: 6 + n].copy(), w.data.ctrl[:n].copy()))

        walker.observer = keep
        fell += simulated.walk(robot, condition, seed)
        walker.observer = None
        rec = {k: np.array([x[i] for x in log]) for i, k in enumerate(("qpos", "qvel", "ctrl"))}
        step = np.diff(rec["qvel"], axis=0) / walker.model.opt.timestep
        rec["qacc"] = np.r_[step, step[-1:]]
        rec["qpos"][:, 7:] += zeros
        heat.append(np.mean(rec["ctrl"][:, :n] ** 2, 0))
        rng = np.random.default_rng([seed, 7])
        speed = rec["qvel"][:, 6:] + rng.uniform(-size, size, (len(step) + 1, n))
        way = gaussian_filter1d(np.tanh(speed / TURN), sensing.SIGMA, axis=0, mode="nearest")
        out += [np.r_[row[:n] / torque, row[n : 2 * n] / torque, way[t], row[2 * n : 3 * n], row[3 * n :] / np.tile(torque, len(points))] for t, row in sensing.rows_of(sensing.sensed(rec, rng, n, walker.feet, size), n, points)]
    missing, asked, way, free, *load = np.array(out).reshape(-1, 4 + len(points), n).swapaxes(0, 1)
    return {"missing": missing, "asked": asked, "way": way, "free": free > 0, "load": np.array(load).reshape(len(points), len(missing), n), "fell": fell, "heat": np.mean(heat, 0)}


def read(x: dict[str, Any], new: dict[str, Any] | None, last: dict[str, Any] | None, share: float = 0.0) -> dict[str, Any]:
    """Each joint's strength loss and friction (quiet torques), from missing = −loss × asked − friction × way + offset. When new, all three are
    fitted; the offset is the maker's model being wrong about this robot, so it is kept for life. After that the fit starts from the last
    reading and moves as far as the walks say. A joint that never moves tells how much friction it has at least: what it withstands.
    share: how much of friction the load carries."""
    n = x["way"].shape[1]
    out: dict[str, Any] = {k: np.zeros(n) for k in ("loss", "friction", "offset", "held")}
    for j in range(n):
        move, still = x["free"][:, j] & (np.abs(x["way"][:, j]) >= MOVING), x["free"][:, j] & (np.abs(x["way"][:, j]) < STILL)
        grows = grown(x["asked"][:, j], share)
        a, y = np.c_[-x["asked"][move, j], -(x["way"][:, j] * grows)[move]], x["missing"][move, j]
        if new is None or last is None:
            a = np.c_[a, np.ones(len(a))]
            out["loss"][j], out["friction"][j], out["offset"][j] = np.linalg.solve(a.T @ a + 1e-3 * np.eye(3), a.T @ y)
        else:
            out["offset"][j], before = new["offset"][j], np.array([last["loss"][j], last["friction"][j]])
            out["loss"][j], out["friction"][j] = before + np.linalg.solve(a.T @ a + TRUST * np.eye(2), a.T @ (y - out["offset"][j] - a @ before))
        if still.any():
            out["held"][j] = np.quantile(np.abs(x["missing"][still, j] + out["loss"][j] * x["asked"][still, j] - out["offset"][j]) / grows[still], HELD)
            if new is not None:
                out["friction"][j] = max(out["friction"][j], new["friction"][j] + out["held"][j] - new["held"][j])
    return {k: v.round(5).tolist() for k, v in out.items()}


def corrected(new: dict[str, Any], now: dict[str, Any], torque: list[float]) -> Correction:
    """The correction for the wear since new."""
    return Correction(tuple(np.subtract(now["loss"], new["loss"]).tolist()), tuple((np.subtract(now["friction"], new["friction"]) * torque).tolist()))


def pushed(task: tuple[str, dict[str, Any], Callable[[Any], None] | None, bool, int]) -> tuple[int, bool]:
    """Whether the robot falls within the run after a push, with or without its correction and its recovery reflex, and whether its alarm
    fired. A run whose alarm never fires is the same with and without the reflex."""
    robot, condition, correction, reflex, seed = task
    walker = simulated.damaged(robot, condition)
    if simulated.worker.get("reflex", (None,))[0] != robot:
        simulated.worker["reflex"] = robot, knob(robot), realistic_walker(robot)[1]
    walker.observer, (_, move, gyro) = correction, simulated.worker["reflex"]
    try:
        run = Episode(walker, seed, condition.get("push", simulated.STRENGTH))
        command, watch = walker.cmd.copy(), GyroAlarm(gyro)
        for _ in range(HORIZON):
            row = run.step(observe=reflex)
            if fallen(row["height"], row["tilt"], walker.fall_height):
                return 1, False
            if reflex and watch.fires(row):
                for r in steps(run, move, row["felt_v"].copy(), command, HORIZON - run.row):
                    if fallen(r["height"], r["tilt"], walker.fall_height):
                        return 1, True
                return 0, True
        return 0, False
    finally:
        walker.observer = None


def lived(task: tuple[str, int, dict[str, Any], list[float]]) -> dict[str, Any]:
    """One robot's checks: when new (twice), then along its life, once correcting itself after every check and once never correcting."""
    robot, c, body, torque = task

    def check(k: int, age: float, walks: int, correction: Correction | None) -> dict[str, Any]:
        seeds = [BASE[robot] + 100_000 + 1000 * c + 20 * k + i for i in range(walks)]
        return felt(robot, aged(body, age, torque, np.random.default_rng([BASE[robot], c, k])), correction, seeds, torque)

    def noted(age: float, x: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
        z = corrected(new, now, torque)
        return {"age": age, "loss": z.loss, "friction": z.friction, "fell": x["fell"], "heat": x["heat"].round(4).tolist()}

    x = check(0, 0.0, FIRST, None)
    new = read(x, None, None)
    out: dict[str, Any] = {"robot": c, "new": new | {"fell": x["fell"], "heat": x["heat"].round(4).tolist()}}
    x = check(1, 0.0, EACH, None)
    again = read(x, new, new)
    for history, correcting in (("self", True), ("never", False)):
        now, out[history] = again, [noted(0.0, x, again)]
        for k, age in enumerate(CHECKS):
            y = check(2 + k, age, EACH, corrected(new, now, torque) if correcting else None)
            now = read(y, new, now)
            out[history].append(noted(age, y, now))
    return out


def correction(arm: str, body: dict[str, Any], age: float, torque: list[float], checks: dict[str, Any]) -> Correction | None:
    """What each arm's motors are told: nothing; the fleet's average wear at that age, the same for every robot; the robot's own reading;
    its true wear."""
    n = len(torque)
    if arm == "reflex":
        return None
    if arm == "self":
        now = next(r for r in checks["self"] if r["age"] == age)
        return Correction(tuple(now["loss"]), tuple(now["friction"]))
    loss, friction = ([mean * (1 - np.exp(-most / mean))] * n for mean, most in (WEAR["strength"], WEAR["friction"]))        # the mean of the capped draws
    if arm == "perfect":
        loss, friction = body["wear"]["strength"], body["wear"]["friction"]
    return Correction(tuple(age * x for x in loss), tuple(age * f * t for f, t in zip(friction, torque, strict=True)))


def fleet_reading(lives: list[dict[str, Any]], age: float) -> Correction:
    """What the fleet's robots read at that age, averaged joint by joint: one correction for all of them, as strong as their own are on average."""
    now = [next(r for r in x["self"] if r["age"] == age) for x in lives]
    return Correction(*(tuple(np.maximum([r[k] for r in now], 0).mean(0).tolist()) for k in ("loss", "friction")))


def tried(task: tuple[str, int, dict[str, Any], float, str, Callable[[Any], None] | None]) -> dict[str, list[int]]:
    """One robot's pushes at one age under one arm; the arm without a correction also gives the robot alone, without its reflex. The arm "bare"
    corrects without the reflex."""
    robot, _, condition, _, arm, z = task
    seeds = [BASE[robot] + 10_000 + i for i in range(PUSHES)]
    runs = [pushed((robot, condition, z, arm != "bare", s)) for s in seeds]
    out = {arm: [fell for fell, _ in runs]}
    if arm == "reflex":
        out["alone"] = [pushed((robot, condition, None, False, s))[0] if fired else fell for s, (fell, fired) in zip(seeds, runs, strict=True)]
    return out


def twinned(task: tuple[str, dict[str, Any], bool]) -> list[int]:
    """The falls of a MuJoCo twin worn as `reading` says, corrected for that reading or not."""
    robot, reading, correcting = task
    faults = [{"joint": j, "kind": "strength", "level": round(max(1 - x, 0.05), 5)} for j, x in enumerate(reading["loss"]) if x > 0]
    twin = {"faults": faults + [{"joint": j, "kind": "friction", "friction_nm": round(x, 5)} for j, x in enumerate(reading["friction"]) if x > 0]}
    z = Correction(tuple(reading["loss"]), tuple(reading["friction"])) if correcting else None
    return [pushed((robot, twin, z, True, BASE[robot] + 20_000 + i))[0] for i in range(TWIN_PUSHES)]


def served(twins: np.ndarray, falls: np.ndarray) -> dict[str, Any]:
    """Robots that leave service for good at the first age their twin falls at least DANGER more often than new ones: the share of ages served,
    and the falls per push in service. twins: extra falls, falls: fall rates; both robots x ages."""
    serving = np.cumprod(~at_least(twins, simulated.DANGER), axis=1).astype(bool)
    return {"served": round(float(serving.mean()), 4), "falls": round(float(falls[serving].mean()), 4) if serving.any() else None}


def intervals(falls: dict[str, Any], digits: int = 4) -> Any:
    """A function that gives a statistic of the fall rates (by arm: robots x ages) with two 95% bootstrap intervals: over robots, as every
    verdict was registered, and over robots and pushes. The robots share their pushes, so only the second covers the luck of the pushes."""
    f = {arm: np.array(x, float) for arm, x in falls.items()}
    robots, pushes = next(iter(f.values())).shape[0], next(iter(f.values())).shape[2]
    rate, everyone = {arm: x.mean(2) for arm, x in f.items()}, np.arange(robots)
    picks = np.random.default_rng(0).integers(0, robots, (BOOT, robots))
    luck = [{arm: x[:, :, q].mean(2) for arm, x in f.items()} for q in np.random.default_rng(1).integers(0, pushes, (BOOT, pushes))]

    def interval(value: Any) -> dict[str, Any]:
        both = [value(r, p) for r, p in zip(luck, picks, strict=True)]
        return {"value": round(float(value(rate, everyone)), digits), "ci95": np.quantile([value(rate, p) for p in picks], [0.025, 0.975]).round(digits).tolist(),
                "ci95_with_pushes": np.quantile(both, [0.025, 0.975]).round(digits).tolist()}

    return interval


def gaps(interval: Any) -> Any:
    """A function that gives how much more often one arm falls than another over some of the pushed ages, with the intervals of `interval`."""
    return lambda a, b, ages=WORN: interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())


def removed(arm: str, base: str = "reflex") -> Any:
    """The share of the falls that wear adds to `base`, over the worn ages, that an arm takes away."""
    return lambda r, p: 1 - (r[arm][p][:, 1:].mean() - r[base][p, 0].mean()) / (r[base][p][:, 1:].mean() - r[base][p, 0].mean())


def carried(r: Any, p: Any) -> float:
    """How many times the wear a corrected robot carries when it falls as often as an uncorrected one: its oldest age over the age at which
    the uncorrected one falls that often, on straight lines between the ages pushed."""
    alone, own = np.maximum.accumulate(r["reflex"][p].mean(0)), r["self"][p][:, -1].mean()
    return PUSHED[-1] / max(float(np.interp(own, alone, (0.0, *PUSHED))), 0.01)


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    """Fall rates by arm and age, and the verdicts, with 95% bootstrap intervals."""
    torque, lives, interval = np.array(t["torque"]), t["lives"], intervals(t["falls"])
    rate = {arm: np.array(f, float).mean(2) for arm, f in t["falls"].items()}                           # robots x (new, PUSHED)
    gap = gaps(interval)
    out: dict[str, Any] = {"fall_rate": {arm: r.mean(0).round(4).tolist() for arm, r in rate.items()},
                           "removed": {arm: interval(removed(arm)) for arm in (*ARMS[1:], "fleet")} | {"bare": interval(removed("bare", "alone"))},
                           "self_minus_average": gap("self", "average"), "self_minus_fleet": gap("self", "fleet"), "self_minus_perfect": gap("self", "perfect"), "self_minus_reflex_new": gap("self", "reflex", NEW),
                           "wear_carried": interval(carried),
                           "oldest_self_minus_new_alone": interval(lambda r, p: (r["self"][p, -1] - r["alone"][p, 0]).mean())}
    twins = {k: np.array(v, float).mean(2) - np.mean(t["twin_new"]) for k, v in t["twins"].items()}
    out["service"] = {"self": served(twins["self"], rate["self"][:, WORN]), "stop_when_worn": served(twins["never"], rate["reflex"][:, WORN])}
    out["twin_spearman"] = {k: round(rho(twins[k].ravel(), (rate[arm][:, WORN] - rate["reflex"][:, :1]).ravel()), 4) for k, arm in (("self", "self"), ("never", "reflex"))}
    true = {k: np.array([b["wear"][k] for b in t["bodies"]]) for k in ("strength", "friction")}
    for history in ("self", "never"):
        rows = []
        for k, age in enumerate((0.0, *CHECKS)):
            loss, friction = np.array([x[history][k]["loss"] for x in lives]), np.array([x[history][k]["friction"] for x in lives]) / torque
            rows.append({"age": age, "loss_rmse": round(float(np.sqrt(np.mean((loss - age * true["strength"]) ** 2))), 4), "friction_rmse": round(float(np.sqrt(np.mean((friction - age * true["friction"]) ** 2))), 4),
                         "walks_fell": sum(x[history][k]["fell"] for x in lives), "heat": round(float(np.mean([np.sum(x[history][k]["heat"]) / np.sum(x["new"]["heat"]) for x in lives])), 4)})
        out[f"checks_{history}"] = rows
    s, stop = out["service"]["self"], out["service"]["stop_when_worn"]
    out["verdicts"] = {"ag1": bool(at_least(out["removed"]["self"]["ci95"][0], 0.5)), "ag2": out["self_minus_average"]["ci95"][1] < 0, "ag3": not above(out["self_minus_perfect"]["ci95"][1], 0.05),
                       "ag4": not above(out["self_minus_reflex_new"]["ci95"][1], 0.05), "ag5": bool(at_least(s["served"], 1.5 * stop["served"])) and s["falls"] is not None and not above(s["falls"], (stop["falls"] or 0.0) + 0.05),
                       "ag6": out["oldest_self_minus_new_alone"]["ci95"][1] < 0, "ag7": out["self_minus_fleet"]["ci95"][1] < 0,
                       "ag8": bool(at_least(out["removed"]["bare"]["ci95_with_pushes"][0], 0.5))}
    return out


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("g1", "h1"):
        torque, rng, ages = simulated.quiet_torques(robot), np.random.default_rng([BASE[robot], 1]), (0.0, *PUSHED)
        bodies = [life(rng, robot, torque, BASE[robot] + c) for c in range(ROBOTS)]
        kept = Checkpoint(simulated.ROOT / f"ageing-{robot}.json", {"robot": robot, "bodies": bodies, "torque": torque, "checks": CHECKS, "pushed": PUSHED, "pushes": [PUSHES, TWIN_PUSHES]})
        lives = kept.collect_in("lives", [(robot, c, b, torque) for c, b in enumerate(bodies)], lived, workers)
        print(robot, "checks done", flush=True)
        conditions = [[aged(b, age, torque, np.random.default_rng([BASE[robot], c, 100 + k])) for k, age in enumerate(ages)] for c, b in enumerate(bodies)]
        tasks = [(robot, c, conditions[c][k], age, arm, correction(arm, b, age, torque, lives[c]))
                 for c, b in enumerate(bodies) for k, age in enumerate(ages) for arm in (ARMS if age else ("reflex", "self"))]
        rows = kept.collect_in("pushes", tasks, tried, workers)
        fleet = [(robot, c, conditions[c][k], age, "fleet", fleet_reading(lives, age)) for c in range(ROBOTS) for k, age in enumerate(ages) if age]
        bare = [(robot, c, conditions[c][k], age, "bare", correction("self", b, age, torque, lives[c])) for c, b in enumerate(bodies) for k, age in enumerate(ages) if age]
        rows = rows + kept.collect_in("fleet", fleet, tried, workers) + kept.collect_in("bare", bare, tried, workers)
        print(robot, "pushes done", flush=True)
        falls: dict[str, Any] = {arm: [[] for _ in bodies] for arm in ("alone", *ARMS, "fleet", "bare")}
        for task, row in zip(tasks + fleet + bare, rows, strict=True):
            for arm, fell in row.items():
                falls[arm][task[1]].append(fell)
                if arm == "reflex" and task[3] == 0:                    # when new there is no wear: these corrections are none
                    for same in ("average", "perfect", "fleet"):
                        falls[same][task[1]].append(fell)
                    falls["bare"][task[1]].append(row["alone"])
        readings = [(k == "self", next(r for r in x[k] if r["age"] == age)) for k in ("self", "never") for x in lives for age in PUSHED]
        twins = kept.collect_in("twins", [(robot, x["self"][0], False) for x in lives] + [(robot, r, own) for own, r in readings], twinned, workers)
        when_new, twins = twins[:ROBOTS], twins[ROBOTS:]
        half = len(twins) // 2
        trials[robot] = {"torque": torque, "bodies": bodies, "lives": lives, "falls": falls, "twin_new": when_new,
                         "twins": {k: [part[i : i + len(PUSHED)] for i in range(0, half, len(PUSHED))] for k, part in (("self", twins[:half]), ("never", twins[half:]))}}
        result[robot] = analysed(trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, "done", flush=True)
    write_json(OUT, result | {"verdicts": {v: all(r["verdicts"][v] for r in result.values()) for v in result["g1"]["verdicts"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
