"""Practice only, exploratory: Specimen's reader, unchanged, under a controller it has never seen (GMT). Each robot is its own G1 (masses, motor
strengths, frictions), wears step by step, reads its own legs from one walk per check, and is corrected by what it read.

    python -m robot.gmt data/gmt 15 24 even|two"""
import json
import os
import pickle
import sys
import types
from itertools import product
from multiprocessing import Pool

import mujoco
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from robot import ageing, sensing
from robot.informed import FIRM

N, LEGS, FIRST, SECONDS = 23, 12, 1000, 10.0
AGES, FEET, PELVIS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5), ("left_ankle_roll_link", "right_ankle_roll_link"), 1
AVERAGE = {"even": (0.0993, 0.4908), "two": (0.35 / 6, 1.75 / 6)}    # each kind's true mean by the design life: share of strength, quiet torques of friction
ARMS, MOTIONS, PUSHES = ("new", "worn", "average", "self", "true"), ("basic_walk", "walk_stand"), (0.0, 1.0)


class Blind:                                        # GMT's script opens a window; this stands in for it
    def __init__(self, *_):
        self.cam = types.SimpleNamespace()

    def render(self):
        pass

    def close(self):
        pass


class Arrays(pickle.Unpickler):                     # the motion files are downloaded pickles: let them build numpy arrays and nothing else
    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name}")


class Fell(Exception):
    pass


def start(folder):
    sys.modules["mujoco_viewer"] = types.SimpleNamespace(MujocoViewer=Blind)  # type: ignore
    sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda x, **_: x)  # type: ignore
    pickle.load = lambda f, **_: Arrays(f).load()
    os.chdir(folder)
    sys.path.append(os.getcwd())
    torch.set_num_threads(1)
    sys.stdout = open(os.devnull, "w")


def two(rng):
    """Two leg joints of the twelve wear out badly, the others not at all."""
    bad = np.isin(np.arange(LEGS), rng.choice(LEGS, 2, replace=False))
    return {"strength": bad * rng.uniform(0.2, 0.5, LEGS), "friction": bad * rng.uniform(1.5, 2.0, LEGS)}


WEARS = {"even": lambda rng: ageing.life(rng, "g1", [1.0] * LEGS, 0)["wear"], "two": two}


def prepare(m):
    """The maker's model of GMT's G1, for the reader. Its physics steps are half as long as Specimen's, so the Gaussian spans twice as many."""
    sensing.SIGMA, sensing.EVERY = 10, 10
    feet = [m.body(f).id for f in FEET]
    soles = {f: [g for g in range(m.ngeom) if m.geom_bodyid[g] == f and (m.geom_contype[g] or m.geom_conaffinity[g])] for f in feet}
    floor = next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE)  # type: ignore
    joints = m.actuator_trnid[:N, 0]
    sensing.nominal.update(robot="gmt", model=m, data=mujoco.MjData(m), soles=soles, floor=floor, limit=m.jnt_actfrcrange[joints].copy(), range=m.jnt_range[joints].copy())  # type: ignore
    return feet


def walk(motion, push, seed, body, wear, fix, keep):
    """One run. body: this unit's masses, strengths and frictions; wear, fix: (loss, friction) per leg joint, there and corrected for."""
    import sim2sim  # type: ignore
    env = sim2sim.HumanoidEnv("assets/pretrained_checkpoints/pretrained.pt", f"assets/motions/{motion}.pkl", device="cpu")
    env.sim_duration, m = SECONDS, env.model
    rng, noise = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    when, way, limit, n, log = int(1000 * rng.uniform(3, 5)), rng.uniform(0, 2 * np.pi), env.torque_limits[:LEGS], 0, []
    m.body_mass[:] *= body["mass"]
    m.body_inertia[:] *= np.array(body["mass"])[:, None]
    mujoco.mj_setConst(m, mujoco.MjData(m))  # type: ignore
    m.dof_solref[6:], m.dof_solimp[6:] = FIRM           # MuJoCo's own dry friction creeps: a light ankle feels only 0.6 of it
    left = np.array(body["strength"]) * np.maximum(1 - wear[0], 0.05)
    m.dof_frictionloss[6 : 6 + LEGS] += np.array(body["friction"]) + wear[1]
    added, keeps = ageing.FEED * np.maximum(fix[1], 0), np.clip(1 - np.maximum(fix[0], 0), ageing.WEAKEST, 1)

    def step(m, d):
        nonlocal n
        u = d.ctrl[:LEGS].copy()
        speed = d.qvel[6 : 6 + LEGS] + noise.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, LEGS)
        u = np.clip((u + added * ageing.direction(speed, u, added)) / keeps, -limit, limit)
        d.ctrl[:LEGS] = u
        if keep:
            log.append((d.qpos.copy(), d.qvel.copy(), d.ctrl[:N].copy()))
        d.ctrl[:LEGS] = u * left
        if n == when:
            d.qvel[:2] += push * np.array([np.cos(way), np.sin(way)])
        mujoco.mj_step(m, d)  # type: ignore
        n += 1
        if d.qpos[2] < 0.45 or 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2) < 0.3:
            raise Fell

    sim2sim.mujoco = types.SimpleNamespace(**{**vars(mujoco), "mj_step": step})
    try:
        env.run()
    except Fell:
        return True, log[1000:-1000]                # the fall itself is not walking
    return False, log[1000:]


def quiet_torque():
    """Each joint's mean |torque| in the maker's robot's quiet walk."""
    import sim2sim  # type: ignore
    m = sim2sim.HumanoidEnv("assets/pretrained_checkpoints/pretrained.pt", "assets/motions/basic_walk.pkl", device="cpu").model
    body, none = {"mass": np.ones(m.nbody), "strength": np.ones(LEGS), "friction": np.zeros(LEGS)}, (np.zeros(LEGS), np.zeros(LEGS))
    return np.mean([np.abs(x[2]) for x in walk("basic_walk", 0.0, 0, body, none, none, True)[1]], 0)


def told(log, seed, quiet):
    """As ageing.felt, for any controller: what the walk tells each joint."""
    rec = {k: np.array([x[i] for x in log]) for i, k in enumerate(("qpos", "qvel", "ctrl"))}
    step = np.diff(rec["qvel"], axis=0) / sensing.nominal["model"].opt.timestep
    rec["qacc"], rng = np.r_[step, step[-1:]], np.random.default_rng([seed, 7])
    speed = rec["qvel"][:, 6:] + rng.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, (len(log), N))
    way = gaussian_filter1d(np.tanh(speed / ageing.TURN), sensing.SIGMA, axis=0, mode="nearest")
    feet = list(sensing.nominal["soles"])
    out = [np.r_[r[:N] / quiet, r[N : 2 * N] / quiet, way[t], r[2 * N : 3 * N]] for t, r in sensing.rows_of(sensing.sensed(rec, rng, N, feet), N)]
    missing, asked, way, free = np.array(out).reshape(-1, 4, N).swapaxes(0, 1)
    return {"missing": missing, "asked": asked, "way": way, "free": free > 0}


def life(task):
    seed, quiet, kind = task
    import sim2sim  # type: ignore
    m = sim2sim.HumanoidEnv("assets/pretrained_checkpoints/pretrained.pt", "assets/motions/basic_walk.pkl", device="cpu").model
    prepare(m)
    rng, legs = np.random.default_rng([seed, 5]), quiet[:LEGS]
    body = {"mass": rng.uniform(0.95, 1.05, m.nbody), "strength": rng.uniform(0.95, 1.05, LEGS), "friction": rng.uniform(0, 0.1, LEGS) * legs}
    w = WEARS[kind](np.random.default_rng([seed, 0]))
    full, none = (np.array(w["strength"]), np.array(w["friction"]) * legs), (np.zeros(LEGS), np.zeros(LEGS))
    stumbles, logs = 0, []
    for k in range(3):
        fell, log = walk("basic_walk", 0.0, seed * 100 + k, body, none, none, True)
        logs.append(told(log, seed * 100 + k, quiet))
    new = last = ageing.read({k: np.concatenate([x[k] for x in logs]) for k in logs[0]}, None, None)
    fix = none
    for i, age in enumerate(AGES):
        fell, log = walk("basic_walk", 0.0, seed * 100 + 10 + i, body, (full[0] * age, full[1] * age), fix, True)
        stumbles += fell
        if len(log) > 1500:
            last = ageing.read(told(log, seed * 100 + 10 + i, quiet), new, last)
            fix = tuple((np.subtract(last[k], new[k])[:LEGS] * (legs if k == "friction" else 1)) for k in ("loss", "friction"))
    worn = (full[0] * AGES[-1], full[1] * AGES[-1])
    fixes = {"new": none, "worn": none, "average": (np.full(LEGS, AVERAGE[kind][0] * AGES[-1]), AVERAGE[kind][1] * AGES[-1] * legs), "self": fix, "true": worn}
    falls = [walk(mo, p, seed, body, none if a == "new" else worn, fixes[a], False)[0] for mo, p, a in product(MOTIONS, PUSHES, ARMS)]
    return {"seed": seed, "falls": falls, "stumbles": stumbles, "true": [(worn[0]).tolist(), (worn[1] / legs).tolist()], "read": [fix[0].tolist(), (fix[1] / legs).tolist()]}


if __name__ == "__main__":
    workers, robots, kind = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    out = os.path.abspath(f"data/gmt-reads-{kind}.json")
    with Pool(workers, start, (sys.argv[1],), maxtasksperchild=1) as pool:
        quiet = np.array(pool.apply(quiet_torque))
        lives = pool.map(life, [(FIRST + s, quiet, kind) for s in range(robots)], chunksize=1)
    with open(out, "w") as f:
        json.dump(lives, f)
    table = np.sum([x["falls"] for x in lives], 0).reshape(len(MOTIONS), len(PUSHES), len(ARMS))
    for (i, mo), (j, p) in product(enumerate(MOTIONS), enumerate(PUSHES)):
        print(f"{mo:10} push {p:g}:", ", ".join(f"{a} {table[i, j, k]}/{robots}" for k, a in enumerate(ARMS)))
    for i, name in enumerate(("strength", "friction")):
        t, r = (np.array([x[k][i] for x in lives]).ravel() for k in ("true", "read"))
        print(name, "read against true: correlation", round(np.corrcoef(t, r)[0, 1], 2), "mean error", round(np.abs(t - r).mean(), 3), "mean wear", round(t.mean(), 3), "slope", round((t @ r) / (t @ t), 2))  # type: ignore
    print("falls in the", len(AGES), "check walks:", sum(x["stumbles"] for x in lives))
