"""Stage SS: does the wear layer know when to stop? Protocol in report/notes.md.

Stage UL's robots and controllers, now in PhysX, while the reader keeps the maker's MuJoCo model. Each robot lives with right readings and with
four faults, of which a load and exchanged readings clearly spoil them. The check trusts each joint's reading only as far as it explains what that joint feels.

    python -m robot.stop --workers 15
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np

from robot import ageing, brains, layer, sensing
from robot.checkpoint import Checkpoint, start_worker, write_json, write_trials
from robot.layer import CHECKS, NEW_WALKS, NONE, PUSHES, TESTED, Wear
from robot.paths import RESULTS, ROOT
from robot.physx import PhysX

OUT, TRIALS = RESULTS / "stop.json", RESULTS / "stop-trials.json.gz"
KINDS, ROBOTS, BOOT = {"even": 24_000, "two": 25_000}, 16, 10_000             # each kind's first seed
WORLDS = {"right": {}, "load": {"load": 10.0}, "model": {"wrong": 0.2}, "late": {"motors": "4 ms late"}, "mixed up": {"swap": True}}
ARMS = {"none": 1.0, "stiffer": 1.5, "half": 1.25, "unchecked": 1.5, "checked": 1.5}       # how many times as stiff every joint is; half halves the extra stiffness too
DOUBT, TRUST = 0.7, 0.9                             # a reading that explains less than the first is not used, more than the second used whole


class Pushed(PhysX):
    """PhysX for one robot. A push changes the pelvis's speed in MuJoCo's data; this hands the change on."""

    def advance(self, m: Any, d: Any) -> None:
        if d.time > 0 and not np.array_equal(d.qvel[:2], self.seen):
            change = np.r_[d.qvel[:2] - self.seen, 0]
            self.robot.set_root_linear_velocity((self.robot.get_root_linear_velocity() + change).astype(np.float32))
        super().advance(m, d)
        self.seen = d.qvel[:2].copy()


def physics(m: Any) -> Any:
    return Pushed(SimpleNamespace(floor=m.geom("floor").id, play={})).advance


def explained(x: dict[str, Any], new: dict[str, Any], own: Wear, legs: np.ndarray) -> np.ndarray:
    """Each leg joint's share of what it feels now and did not feel when new that this correction explains: 1 all of it, below 0 worse than
    nothing. own in shares of strength and usual torques, as the motors would use it."""
    loss, friction, out = np.clip(own[0], 0, 1 - ageing.WEAKEST), np.maximum(own[1], 0), np.zeros(12)
    for k, j in enumerate(legs):
        use = x["free"][:, j] & (np.abs(x["way"][:, j]) >= ageing.MOVING)
        asked, way = x["asked"][use, j], x["way"][use, j]
        change = x["missing"][use, j] + new["loss"][j] * asked + new["friction"][j] * way - new["offset"][j]
        out[k] = 1 - np.sum((change + loss[k] * asked + friction[k] * way) ** 2) / max(np.sum(change**2), 1e-9)
    return out


def trusted(share: np.ndarray) -> np.ndarray:
    return np.clip((share - DOUBT) / (TRUST - DOUBT), 0, 1)


def mistaken(size: float, seed: int) -> None:
    """Make the maker's model wrong: every mass by up to this share, every centre of mass by up to a tenth of it in metres."""
    m, rng = sensing.nominal["model"], np.random.default_rng([seed, 9])
    k = rng.uniform(1 - size, 1 + size, m.nbody)
    m.body_mass[:] *= k
    m.body_inertia[:] *= k[:, None]
    m.body_ipos[1:] += rng.uniform(-size / 10, size / 10, (m.nbody - 1, 3))
    mujoco.mj_setConst(m, sensing.nominal["data"])  # type: ignore[attr-defined]


def lived(task: tuple[str, str, int, list[float]]) -> dict[str, Any]:
    """One robot's five lives under one controller. All arms of a life share its readings, which are taken while the checked correction acts. A walk
    that two lives or arms have in common is simulated once."""
    name, kind, seed, usual = task
    robot, torque = brains.BRAINS[name].robot, np.array(usual)
    legs, rng, size = brains.LEGS[robot], np.random.default_rng([seed, 5]), torque[brains.LEGS[robot]]
    body = {"mass": rng.uniform(0.95, 1.05, brains.made(robot).nbody), "strength": rng.uniform(0.95, 1.05, 12), "friction": rng.uniform(0, 0.1, 12) * size}
    loss, friction = layer.drawn(kind, np.random.default_rng([seed, 0]))
    known: dict[Any, Any] = {}
    out: dict[str, Any] = {"task": [name, kind, seed], "falls": [], "trust": [], "explained": [], "read": []}

    def walk(age: float, fix: Wear, s: int, push: float, stiffer: float, motors: str, load: float, keep: bool) -> Any:
        key = age, fix[0].tobytes(), fix[1].tobytes(), s, push, stiffer, motors, load
        if key not in known:
            fell, _, log = layer.walk(name, body, (loss * age, friction * age * size), fix, s, push, keep, stiffer, motors, load, physics)
            if keep and age:                                                # a check's log is large and no other life needs it
                return log
            known[key] = log if keep else fell
        return known[key]

    for world in WORLDS.values():
        layer.prepare(brains.model(robot), robot)
        motors, load = world.get("motors", "slow"), world.get("load", 0.0)
        if "wrong" in world:
            mistaken(world["wrong"], seed)
        logs = [(s, walk(0.0, NONE, s, 0.0, 1.0, motors, 0.0, True)) for s in range(seed * 100, seed * 100 + NEW_WALKS)]
        first = [layer.told(log, s, torque) for s, log in logs if len(log) > 1]
        new = last = ageing.read({k: np.concatenate([x[k] for x in first]) for k in first[0]}, None, None) if first else {}
        own, share = (np.zeros(12), np.zeros(12)), np.zeros(12)
        life: dict[str, list[Any]] = {"falls": [], "trust": [], "explained": [], "read": []}
        for i, age in enumerate(CHECKS):
            s, trust = seed * 100 + 10 + i, trusted(share)
            log = walk(age, (trust * own[0], trust * own[1] * size), s, 0.0, 1.0, motors, load, True)
            if first and len(log) > 750:
                x = layer.told(log, s, torque)
                last = ageing.read(x, new, last)
                own = np.subtract(last["loss"], new["loss"])[legs], np.subtract(last["friction"], new["friction"])[legs]
                if "swap" in world:
                    own = np.roll(own[0], 6), np.roll(own[1], 6)                    # each leg gets the other's
                share = explained(x, new, own, legs)
                trust = trusted(share)
            if age in TESTED:
                whole = own[0], own[1] * size
                fix = {"none": NONE, "stiffer": NONE, "half": (whole[0] / 2, whole[1] / 2), "unchecked": whole, "checked": (trust * whole[0], trust * whole[1])}
                life["falls"].append([[int(walk(age, fix[a], seed * 100 + 50 + 10 * TESTED.index(age) + p, push, ARMS[a], motors, load, False)) for a in ARMS] for p, push in enumerate(PUSHES)])
                life["trust"].append(trust.round(3).tolist())
                life["explained"].append(share.round(3).tolist())
                life["read"].append([own[0].round(4).tolist(), own[1].round(4).tolist()])
        for k, v in life.items():
            out[k].append(v)
    return out


def analysed(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Falls by life and arm, and each comparison in falls per 100 walks with a 95% interval over robots, resampled within each kind of wear, with
    everything a robot went through kept together."""
    names, seeds = list(brains.BRAINS), {k: sorted({t["task"][2] for t in trials if t["task"][1] == k}) for k in KINDS}
    at = {tuple(t["task"]): np.array(t["falls"]) for t in trials}
    falls = {k: np.array([[at[n, k, s] for n in names] for s in seeds[k]]) for k in KINDS}      # robot, controller, life, age, push, arm
    rng = np.random.default_rng(0)
    draws = {k: rng.integers(0, len(f), (BOOT, len(f))) for k, f in falls.items()}
    worn, every, arms, worlds = slice(1, None), slice(None), list(ARMS), list(WORLDS)

    def summed(lives: list[str], ages: slice, *pair: str) -> tuple[np.ndarray, np.ndarray, int]:
        f = {k: x[:, :, [worlds.index(w) for w in lives]][:, :, :, ages].sum((1, 2, 3, 4))[:, [arms.index(a) for a in pair]] for k, x in falls.items()}
        walks = sum(x[:, :, 0, ages, :, 0].size for x in falls.values()) * len(lives)
        return sum((x.sum(0) for x in f.values()), np.zeros(2)), sum((f[k][draws[k]].sum(1) for k in f), np.zeros((BOOT, 2))), walks

    def more(a: str, b: str, lives: list[str], ages: slice = every) -> dict[str, Any]:
        total, boot, walks = summed(lives, ages, a, b)
        return {"falls": [int(x) for x in total], "walks": walks, "value": round(100 * (total[0] - total[1]) / walks, 3),
                "interval": [round(float(q), 3) for q in np.quantile(100 * (boot[:, 0] - boot[:, 1]) / walks, (0.025, 0.975))]}

    def removed(a: str) -> dict[str, Any]:
        total, boot, _ = summed(["right"], worn, "none", a)
        return {"value": round(1 - total[1] / total[0], 4), "interval": [round(float(q), 4) for q in np.quantile(1 - boot[:, 1] / np.maximum(boot[:, 0], 1), (0.025, 0.975))]}

    faults = worlds[1:]
    r = {"SS1": more("checked", "none", faults), "SS1 by fault": {w: more("checked", "none", [w]) for w in faults}, "SS2": more("unchecked", "checked", faults),
         "SS3": {a: removed(a) for a in ("checked", "unchecked")}, "SS4": removed("unchecked"), "SS5": more("half", "checked", worlds),
         "SS6": more("stiffer", "checked", ["right"], worn), "SS7": more("checked", "stiffer", faults),
         "unchecked against none by fault, new robots": {w: more("unchecked", "none", [w], slice(0, 1)) for w in faults}, "unchecked against checked by fault": {w: more("unchecked", "checked", [w]) for w in faults}}
    met = {"SS1": r["SS1"]["interval"][1] <= 1 and all(x["interval"][1] <= 3 for x in r["SS1 by fault"].values()), "SS2": r["SS2"]["interval"][0] > 0,
           "SS3": r["SS3"]["checked"]["value"] >= 0.8 * r["SS3"]["unchecked"]["value"], "SS4": r["SS4"]["value"] >= 0.5 and r["SS4"]["interval"][0] >= 0.4,
           "SS5": r["SS5"]["interval"][0] > 0, "SS6": r["SS6"]["interval"][0] > 0, "SS7": r["SS7"]["interval"][1] <= 1}
    table = {w: {a: np.sum([x[:, :, i, :, :, j].sum((0, 1, 3)) for x in falls.values()], 0).tolist() for j, a in enumerate(arms)} for i, w in enumerate(worlds)}
    each = {n: {w: {a: int(sum(x[:, c, i, :, :, j].sum() for x in falls.values())) for j, a in enumerate(arms)} for i, w in enumerate(worlds)} for c, n in enumerate(names)}
    trust = {w: np.mean([np.array(t["trust"][i])[1:] for t in trials]).round(2).item() for i, w in enumerate(worlds)}
    return {"met": {k: bool(v) for k, v in met.items()}, "comparisons": r, "falls by age": table, "walks per number": int(next(iter(falls.values()))[:, :, 0, 0, :, 0].size * len(KINDS)), "falls by controller": each, "mean trust, worn": trust}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--practice", type=int, default=0, help="this many practice robots of each kind, printed and not saved")
    p.add_argument("--run-dir", type=Path, default=ROOT / "data" / "stop")
    args = p.parse_args()
    robots = {k: [(6_860 if args.practice else first) + s for s in range(args.practice or ROBOTS)] for k, first in KINDS.items()}
    with Pool(args.workers, start_worker) as pool:
        each = dict(zip(brains.BRAINS, pool.map(layer.usual, brains.BRAINS), strict=True))
    torque = {r: np.mean([q for n, q in each.items() if brains.BRAINS[n].robot == r], 0).round(4).tolist() for r in brains.BODY}
    tasks = [(n, k, robots[k][i], torque[brains.BRAINS[n].robot]) for i in range(args.practice or ROBOTS) for k in KINDS for n in brains.BRAINS]
    plan = {"stage": "SS", "robots": robots, "ages": TESTED, "pushes": PUSHES, "arms": ARMS, "lives": WORLDS, "trust": [DOUBT, TRUST], "usual torque": torque}
    trials = Checkpoint(args.run_dir / f"stop{'-practice' * bool(args.practice)}.json", plan).collect_in("lives", tasks, lived, args.workers)
    if args.practice:
        print(json.dumps(analysed(trials), indent=1))
    else:
        write_trials(TRIALS, trials)
        write_json(OUT, analysed(trials))


if __name__ == "__main__":
    main()
