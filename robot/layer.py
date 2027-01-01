"""Stage UL: one wear layer under eight published controllers. Protocol in report/notes.md.

The same reader and correction, with the same settings, work under eight walkers from five projects, on two robots. The same worn robots walk under
every controller. Each has its own masses, motor strengths and joint frictions; its legs wear; at every quarter of a design life it reads itself
from one quiet walk. New, at half a life, at one and at one and a half it walks and is pushed, with its own correction and with its rivals'.

    python -m robot.layer --workers 15
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from robot import ageing, brains, sensing
from robot.checkpoint import Checkpoint, start_worker, write_json, write_trials
from robot.paths import RESULTS, ROOT

OUT, TRIALS = RESULTS / "layer.json", RESULTS / "layer-trials.json.gz"
KINDS, ROBOTS, SECONDS, NEW_WALKS, BOOT = {"even": 22_000, "two": 23_000}, 32, 10.0, 3, 10_000       # each kind's first seed
CHECKS, TESTED, PUSHES = tuple(k / 4 for k in range(7)), (0.0, 0.5, 1.0, 1.5), (0.0, 0.5, 1.0)       # ages in design lives; sudden changes of speed (m/s)
FIRST = RESULTS / "layer-first.json", RESULTS / "layer-first-trials.json.gz"          # the first test, whose damping rose too and whose hip rolls had a wrong limit
MOTORS = {"slow": (1, 60.0, 1), "ideal": (0, 0.0, 4), "4 ms late": (2, 0.0, 4)}       # how late the torque comes (steps of 2 ms), its bandwidth (Hz; 0: at once), and the share of the robots tested with them
GAIN = {"none": 1.0, "stiffer": 1.5, "stiffest": 2.0, "one for all": 1.5, "average": 1.5, "self": 1.0, "self, stiffer": 1.5, "true, stiffer": 1.5}
ARMS = tuple(GAIN)                                  # and how many times as stiff every joint is, its damping unchanged: in practice 1.5 suited the averages best, 2 a robot that only stiffens
AVERAGE = {"even": (0.0993, 0.4908), "two": (0.35 / 6, 1.75 / 6)}   # each kind's true mean by the design life: share of strength, usual torques of friction
LIFT = 0.006                                        # a foot this high is in the air (m); Specimen's 0.02 came from walkers that lift their feet high
BACK = np.array([-0.05, 0.0, 0.05])                  # where a load sits, from the trunk's centre of mass (m)
Wear = tuple[np.ndarray, np.ndarray]                # lost strength (share) and added friction (N m) of each leg joint
NONE: Wear = np.zeros(12), np.zeros(12)


def drawn(kind: str, rng: np.random.Generator) -> Wear:
    """A robot's wear by the design life, friction in usual torques. even: every joint, most a little and a few a lot. two: two joints badly."""
    if kind == "even":
        w = ageing.life(rng, "g1", [1.0] * 12, 0)["wear"]
        return np.array(w["strength"]), np.array(w["friction"])
    bad = np.isin(np.arange(12), rng.choice(12, 2, replace=False))
    return bad * rng.uniform(0.2, 0.5, 12), bad * rng.uniform(1.5, 2.0, 12)


def prepare(m: Any, robot: str) -> None:
    """The maker's model, which is all that the reader knows."""
    sensing.GAP, body = LIFT, m.geom_bodyid
    solid = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    soles = {f: [g for g in solid if f in (body[g], m.body_parentid[body[g]])] for f in (m.body(name).id for name in brains.FEET[robot])}
    sensing.nominal.update(robot=robot, model=m, data=mujoco.MjData(m), soles=soles, floor=m.geom("floor").id,  # type: ignore[attr-defined]
                           limit=m.jnt_actfrcrange[1:].copy(), range=m.jnt_range[1:].copy())


class Motors:
    """The worn legs, and the layer that asks them for what their wear takes away. A worn motor gives its share of what is asked, and what is
    asked never passes the new motor's limit, so it never gives more than its share of that limit."""

    def __init__(self, robot: str, m: Any, left: np.ndarray, added: np.ndarray, fix: Wear, seed: int, push: float, keep: bool, late: int = 0, band: float = 0.0) -> None:
        self.legs, self.left, self.keep = brains.LEGS[robot], left, keep
        self.log: list[Any] = []
        self.limit, self.added = m.jnt_actfrcrange[1:][self.legs, 1], ageing.FEED * np.maximum(fix[1], 0)
        self.keeps, self.noise = np.clip(1 - np.maximum(fix[0], 0), ageing.WEAKEST, 1), np.random.default_rng([seed, 2])
        rng = np.random.default_rng([seed, 1])
        way = rng.uniform(0, 2 * np.pi)
        self.when, self.kick = rng.uniform(3, 5), push * np.array([np.cos(way), np.sin(way)])
        self.heat, self.steps = 0.0, 0
        self.coming, self.reached, self.share = [np.zeros(m.nv - 6)] * late, np.zeros(m.nv - 6), 1 - np.exp(-2 * np.pi * band * brains.DT) if band else 1.0
        m.dof_frictionloss[6 + self.legs] += added

    def __call__(self, d: Any, asked: np.ndarray) -> np.ndarray:
        u, legs = asked[self.legs], self.legs
        speed = d.qvel[6 + legs] + self.noise.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, 12)
        u = np.clip((u + self.added * ageing.direction(speed, u, self.added)) / self.keeps, -self.limit, self.limit)
        given = asked.copy()
        given[legs] = u
        if self.keep:
            self.log.append((d.qpos.copy(), d.qvel.copy(), given.copy()))
        self.heat, self.steps = self.heat + float(np.mean((u / self.limit) ** 2)), self.steps + 1
        given[legs] = u * self.left
        if self.when <= d.time < self.when + brains.DT:
            d.qvel[:2] += self.kick
        self.coming.append(given)
        self.reached = self.reached + (self.coming.pop(0) - self.reached) * self.share
        return self.reached


def walk(name: str, body: dict[str, np.ndarray], wear: Wear, fix: Wear, seed: int, push: float = 0.0, keep: bool = False, stiffer: float = 1.0, motors: str = "ideal",
         load: float = 0.0, physics: Any = None) -> tuple[bool, float, list[Any]]:
    """Whether it fell; its motors' heat, as the mean squared share of the limit asked for; and the walk after its first second. load: kg on the
    back of its trunk. physics(m): the step of another engine for this robot."""
    b = brains.BRAINS[name]()
    b.kp = b.kp * stiffer
    m, rng = brains.model(b.robot), np.random.default_rng([seed, 3])
    m.body_mass[:] *= body["mass"]
    m.body_inertia[:] *= body["mass"][:, None]
    if load:
        t = m.body(brains.TRUNK[b.robot]).id
        m.body_ipos[t] += load / (m.body_mass[t] + load) * BACK
        m.body_mass[t], m.body_inertia[t] = m.body_mass[t] + load, m.body_inertia[t] + load * 0.02
    mujoco.mj_setConst(m, mujoco.MjData(m))  # type: ignore[attr-defined]
    motor = Motors(b.robot, m, body["strength"] * np.maximum(1 - wear[0], 0.05), body["friction"] + wear[1], fix, seed, push, keep, *MOTORS[motors][:2])
    fell = brains.walk(b, m, SECONDS, (rng.uniform(0.3, 0.7), rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2)), motor, physics and physics(m))[0] is not None
    return fell, motor.heat / motor.steps, motor.log[500:-500] if fell else motor.log[500:]


def told(log: list[Any], seed: int, torque: np.ndarray) -> dict[str, Any]:
    """As ageing.felt, for any controller: what a walk tells each joint."""
    rec, n = {k: np.array([x[i] for x in log]) for i, k in enumerate(("qpos", "qvel", "ctrl"))}, len(torque)
    step = np.diff(rec["qvel"], axis=0) / brains.DT
    rec["qacc"], rng = np.r_[step, step[-1:]], np.random.default_rng([seed, 7])
    speed = rec["qvel"][:, 6:] + rng.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, (len(log), n))
    way = gaussian_filter1d(np.tanh(speed / ageing.TURN), sensing.SIGMA, axis=0, mode="nearest")
    out = [np.r_[r[:n] / torque, r[n : 2 * n] / torque, way[t], r[2 * n : 3 * n]] for t, r in sensing.rows_of(sensing.sensed(rec, rng, n, list(sensing.nominal["soles"])), n)]
    missing, asked, way, free = np.array(out).reshape(-1, 4, n).swapaxes(0, 1)
    return {"missing": missing, "asked": asked, "way": way, "free": free > 0}


def usual(name: str) -> np.ndarray:
    """Each joint's mean |torque| when the maker's robot walks quietly under this controller."""
    m = brains.model(brains.BRAINS[name].robot)
    body = {"mass": np.ones(m.nbody), "strength": np.ones(12), "friction": np.zeros(12)}
    return np.mean([np.abs(x[2]) for s in range(3) for x in walk(name, body, NONE, NONE, s, keep=True)[2]], 0)


def fixes(kind: str, age: float, size: np.ndarray, own: Wear, wear: Wear) -> dict[str, Wear]:
    """What each arm corrects for. average: this kind's true mean at this very age. one for all: the true mean over every robot tested, new ones too."""
    mean, (loss, friction) = np.mean(TESTED) * np.mean(list(AVERAGE.values()), 0), AVERAGE[kind]
    return {"none": NONE, "stiffer": NONE, "stiffest": NONE, "one for all": (np.full(12, mean[0]), mean[1] * size), "average": (np.full(12, age * loss), age * friction * size),
            "self": own, "self, stiffer": own, "true, stiffer": wear}


def lived(task: tuple[str, str, int, list[float], str]) -> dict[str, Any]:
    """One robot's life under one controller: falls and heat by age, push and arm, and what it read."""
    name, kind, seed, usual_torque, motors = task
    robot, torque = brains.BRAINS[name].robot, np.array(usual_torque)
    legs, m = brains.LEGS[robot], brains.model(robot)
    prepare(m, robot)
    rng, size = np.random.default_rng([seed, 5]), torque[legs]
    body = {"mass": rng.uniform(0.95, 1.05, m.nbody), "strength": rng.uniform(0.95, 1.05, 12), "friction": rng.uniform(0, 0.1, 12) * size}
    loss, friction = drawn(kind, np.random.default_rng([seed, 0]))
    walks = [(seed * 100 + k, walk(name, body, NONE, NONE, seed * 100 + k, keep=True, motors=motors)[2]) for k in range(NEW_WALKS)]
    logs = [told(log, s, torque) for s, log in walks if len(log) > 1]         # a robot that falls at once cannot be read, and without a reading when new it never corrects itself
    new = last = ageing.read({k: np.concatenate([x[k] for x in logs]) for k in logs[0]}, None, None) if logs else {}
    own, out = NONE, {"motors": motors, "task": [name, kind, seed], "falls": [], "heat": [], "stumbles": 0, "true": [], "read": []}
    for i, age in enumerate(CHECKS):
        wear, s = (loss * age, friction * age * size), seed * 100 + 10 + i
        fell, _, log = walk(name, body, wear, own, s, keep=True, motors=motors)
        out["stumbles"] += fell
        if logs and len(log) > 750:
            last = ageing.read(told(log, s, torque), new, last)
            own = np.subtract(last["loss"], new["loss"])[legs], np.subtract(last["friction"], new["friction"])[legs] * size
        if age in TESTED:
            fix, runs = fixes(kind, age, size, own, wear), []
            for p, push in enumerate(PUSHES):
                runs.append([walk(name, body, wear, fix[a], seed * 100 + 50 + 10 * TESTED.index(age) + p, push, stiffer=GAIN[a], motors=motors)[:2] for a in ARMS])
            out["falls"].append([[int(r[0]) for r in row] for row in runs])
            out["heat"].append([[round(r[1], 5) for r in row] for row in runs])
            out["true"].append([(wear[0]).round(4).tolist(), (wear[1] / size).round(4).tolist()])
            out["read"].append([(own[0]).round(4).tolist(), (own[1] / size).round(4).tolist()])
    return out


def analysed(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Falls by arm, and each comparison with a 95% interval over robots, resampled within each kind of wear, with everything a robot went
    through (every controller, age and push) kept together."""
    names, seeds = list(brains.BRAINS), {k: sorted({t["task"][2] for t in trials if t["task"][1] == k}) for k in KINDS}
    at = {tuple(t["task"]): np.array(t["falls"]) for t in trials}
    falls = {k: np.array([[at[n, k, s] for n in names] for s in seeds[k]]) for k in KINDS}      # robot, controller, age, push, arm
    rng = np.random.default_rng(0)
    draws = {k: rng.integers(0, len(f), (BOOT, len(f))) for k, f in falls.items()}

    def summed(kinds: Any, ages: slice, share: bool, *arms: str) -> dict[str, Any]:
        f = {k: falls[k][:, :, ages].sum((1, 2, 3))[:, [ARMS.index(a) for a in arms]] for k in kinds}
        total, boot = sum(x.sum(0) for x in f.values()), sum(f[k][draws[k]].sum(1) for k in kinds)
        walks = sum(falls[k][:, :, ages, :, 0].size for k in kinds)
        both = [(x[..., 0] - x[..., 1]) / (np.maximum(x[..., 0], 1) if share else walks) for x in (np.array(total), np.array(boot))]
        return {"value": round(float(both[0]), 4), "interval": [round(float(q), 4) for q in np.quantile(both[1], (0.025, 0.975))]}

    worn, new, every, me = slice(1, None), slice(0, 1), slice(None), "self, stiffer"
    by = {n: {a: int(sum(f[:, i, 1:, :, j].sum() for f in falls.values())) for j, a in enumerate(ARMS)} for i, n in enumerate(names)}
    r = {"UL1": summed(KINDS, worn, True, "none", me), "UL2": by, "UL3": summed(KINDS, every, False, "one for all", me), "UL4": summed(["two"], worn, False, "average", me),
         "UL5": summed(KINDS, new, False, me, "none"), "UL6": summed(KINDS, worn, False, "stiffest", me),
         "average, even wear": summed(["even"], worn, False, "average", me), "average, all worn": summed(KINDS, worn, False, "average", me), "gains alone": summed(KINDS, worn, False, "self", me)}
    met = {"UL1": r["UL1"]["value"] >= 0.5 and r["UL1"]["interval"][0] >= 0.4, "UL2": all(x[me] < x["none"] for x in by.values()), "UL3": r["UL3"]["interval"][0] > 0,
           "UL4": r["UL4"]["interval"][0] > 0, "UL5": r["UL5"]["interval"][1] <= 0.03, "UL6": r["UL6"]["interval"][0] > 0}
    heat = np.array([t["heat"] for t in trials])
    table = {k: {a: f[..., j].sum((0, 1, 3)).tolist() for j, a in enumerate(ARMS)} for k, f in falls.items()}
    corr = {n: [round(float(np.corrcoef([np.ravel([np.array(t[w])[1:, i] for t in trials if t["task"][0] == n]) for w in ("true", "read")])[0, 1]), 2) for i in (0, 1)] for n in names}
    return {"met": {k: bool(v) for k, v in met.items()}, "comparisons": r, "falls by age": table, "walks per number": int(falls["even"][:, :, 0, :, 0].size),
            "heat over no correction, worn": {a: round(float(heat[:, 1:, 0, j].mean() / heat[:, 1:, 0, 0].mean()), 2) for j, a in enumerate(ARMS)},
            "reading, correlation of strength and friction": corr, "falls in check walks": {n: int(sum(t["stumbles"] for t in trials if t["task"][0] == n)) for n in names}}


def by_motors(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """The goals are judged with slow motors."""
    return {w: analysed([t for t in trials if t["motors"] == w]) for w in MOTORS}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--practice", type=int, default=0, help="this many practice robots of each kind, printed and not saved")
    p.add_argument("--run-dir", type=Path, default=ROOT / "data" / "layer-slow")
    args = p.parse_args()
    robots = {k: [(6_600 if args.practice else first) + s for s in range(args.practice or ROBOTS)] for k, first in KINDS.items()}
    with Pool(args.workers, start_worker) as pool:
        each = dict(zip(brains.BRAINS, pool.map(usual, brains.BRAINS), strict=True))
        torque = {r: np.mean([q for n, q in each.items() if brains.BRAINS[n].robot == r], 0).round(4).tolist() for r in brains.BODY}
    tasks = [(n, k, s, torque[brains.BRAINS[n].robot], w) for w, (*_, share) in MOTORS.items() for k in KINDS for s in robots[k][: max(1, len(robots[k]) // share)] for n in brains.BRAINS]
    plan = {"stage": "UL", "robots": robots, "ages": TESTED, "pushes": PUSHES, "arms": GAIN, "motors": MOTORS, "usual torque": torque}
    trials = Checkpoint(args.run_dir / f"layer{'-practice' * bool(args.practice)}.json", plan).collect_in("lives", tasks, lived, args.workers)
    if args.practice:
        print(json.dumps(by_motors(trials), indent=1))
    else:
        write_trials(TRIALS, trials)
        write_json(OUT, by_motors(trials))


if __name__ == "__main__":
    main()
