"""One wear layer under published controllers it was never made for: the same reader and correction, with the same settings, under every one.

The same worn robots walk under every controller. Each robot has its own masses, motor strengths and joint frictions; its legs wear to 1.5 design
lives; at six ages it reads itself from one quiet walk; then it is pushed. PRACTICE seeds only.
    python layer.py even|two <robots> <workers> [controller ...]"""
import json
import sys
from multiprocessing import Pool

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

import brains
from robot import ageing, sensing

AGES, SECONDS, NEW_WALKS, FIRST = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5), 10.0, 3, 6000
ARMS, PUSHES = ("new", "new+", "worn", "worn+", "average", "average+", "self", "self+", "true", "true+"), (0.0, 0.5, 0.5, 1.0, 1.0)      # +: every gain 1.5 times as high
AVERAGE = {"even": (0.0993, 0.4908), "two": (0.35 / 6, 1.75 / 6)}      # each kind's true mean by the design life: share of strength, reference torques
STIFFER = 1.5


def two(rng):
    """Two leg joints of the twelve wear out badly, the others not at all."""
    bad = np.isin(np.arange(12), rng.choice(12, 2, replace=False))
    return {"strength": bad * rng.uniform(0.2, 0.5, 12), "friction": bad * rng.uniform(1.5, 2.0, 12)}


WEARS = {"even": lambda rng: ageing.life(rng, "g1", [1.0] * 12, 0)["wear"], "two": two}


def prepare(m, robot):
    """The maker's model, which is all that the reader knows."""
    sensing.GAP = 0.006                             # Specimen's 0.02 m came from one walker; controllers that barely lift their feet were never read
    feet = [m.body(f).id for f in brains.FEET[robot]]
    soles = {f: [g for g in range(m.ngeom) if m.body_parentid[m.geom_bodyid[g]] == f or m.geom_bodyid[g] == f if m.geom_contype[g] or m.geom_conaffinity[g]] for f in feet}
    sensing.nominal.update(robot=robot, model=m, data=mujoco.MjData(m), soles=soles, floor=m.geom("floor").id, limit=m.jnt_actfrcrange[1:].copy(), range=m.jnt_range[1:].copy())


class Motors:
    """The worn legs, and the layer that asks them for what their wear takes away."""

    def __init__(self, robot, m, left, added, fix, seed, push, keep):
        self.legs, self.left, self.keep, self.log = brains.LEGS[robot], left, keep, []
        self.limit, self.added = m.jnt_actfrcrange[1:][self.legs], ageing.FEED * np.maximum(fix[1], 0)
        self.keeps, self.noise = np.clip(1 - np.maximum(fix[0], 0), ageing.WEAKEST, 1), np.random.default_rng([seed, 2])
        rng = np.random.default_rng([seed, 1])
        way = rng.uniform(0, 2 * np.pi)
        self.when, self.kick = rng.uniform(3, 5), push * np.array([np.cos(way), np.sin(way)])
        m.dof_frictionloss[6 + self.legs] += added

    def __call__(self, d, asked):
        u, legs = asked[self.legs], self.legs
        speed = d.qvel[6 + legs] + self.noise.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, 12)
        u = np.clip((u + self.added * ageing.direction(speed, u, self.added)) / self.keeps, self.limit[:, 0], self.limit[:, 1])
        given = asked.copy()
        given[legs] = u
        if self.keep:
            self.log.append((d.qpos.copy(), d.qvel.copy(), given.copy()))
        given[legs] = u * self.left
        if self.when <= d.time < self.when + brains.DT:
            d.qvel[:2] += self.kick
        return given


def unit(robot, seed, body):
    m = brains.model(robot)
    m.body_mass[:] *= body["mass"]
    m.body_inertia[:] *= body["mass"][:, None]
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def walk(name, body, wear, fix, seed, push=0.0, keep=False, stiffer=1.0):
    b = brains.BRAINS[name]()
    b.kp, b.kd = b.kp * stiffer, b.kd * stiffer
    m, rng = unit(b.robot, seed, body), np.random.default_rng([seed, 3])
    motors = Motors(b.robot, m, body["strength"] * np.maximum(1 - wear[0], 0.05), body["friction"] + wear[1], fix, seed, push, keep)
    fell, _ = brains.walk(b, m, SECONDS, (rng.uniform(0.3, 0.7), rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2)), motors)
    return fell, motors.log[500:] if fell is None else motors.log[500:-500]


def told(log, seed, torque):
    """As ageing.felt, for any controller: what a walk tells each joint."""
    rec, n = {k: np.array([x[i] for x in log]) for i, k in enumerate(("qpos", "qvel", "ctrl"))}, len(torque)
    step = np.diff(rec["qvel"], axis=0) / brains.DT
    rec["qacc"], rng = np.r_[step, step[-1:]], np.random.default_rng([seed, 7])
    speed = rec["qvel"][:, 6:] + rng.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, (len(log), n))
    way = gaussian_filter1d(np.tanh(speed / ageing.TURN), sensing.SIGMA, axis=0, mode="nearest")
    out = [np.r_[r[:n] / torque, r[n : 2 * n] / torque, way[t], r[2 * n : 3 * n]] for t, r in sensing.rows_of(sensing.sensed(rec, rng, n, list(sensing.nominal["soles"])), n)]
    missing, asked, way, free = np.array(out).reshape(-1, 4, n).swapaxes(0, 1)
    return {"missing": missing, "asked": asked, "way": way, "free": free > 0}


NONE = np.zeros(12), np.zeros(12)


def plain(robot):
    return {"mass": np.ones(brains.model(robot).nbody), "strength": np.ones(12), "friction": np.zeros(12)}


def quiet(name):
    """Each joint's mean |torque| when the maker's robot walks quietly under this controller."""
    return np.mean([np.abs(x[2]) for s in range(3) for x in walk(name, plain(brains.BRAINS[name].robot), NONE, NONE, s, keep=True)[1]], 0)


def life(task):
    name, seed, kind, torque = task
    robot = brains.BRAINS[name].robot
    legs, m = brains.LEGS[robot], brains.model(robot)
    prepare(m, robot)
    rng, size = np.random.default_rng([seed, 5]), torque[legs]
    body = {"mass": rng.uniform(0.95, 1.05, m.nbody), "strength": rng.uniform(0.95, 1.05, 12), "friction": rng.uniform(0, 0.1, 12) * size}
    w = WEARS[kind](np.random.default_rng([seed, 0]))
    full, stumbles, logs = (np.array(w["strength"]), np.array(w["friction"]) * size), 0, []
    for k in range(NEW_WALKS):
        logs.append(told(walk(name, body, NONE, NONE, seed * 100 + k, keep=True)[1], seed * 100 + k, torque))
    new = last = ageing.read({k: np.concatenate([x[k] for x in logs]) for k in logs[0]}, None, None)
    fix = NONE
    for i, age in enumerate(AGES):
        s = seed * 100 + 10 + i
        fell, log = walk(name, body, (full[0] * age, full[1] * age), fix, s, keep=True)
        stumbles += fell is not None
        if len(log) > 750:
            last = ageing.read(told(log, s, torque), new, last)
            fix = np.subtract(last["loss"], new["loss"])[legs], np.subtract(last["friction"], new["friction"])[legs] * size
    worn, average = (full[0] * AGES[-1], full[1] * AGES[-1]), (np.full(12, AVERAGE[kind][0] * AGES[-1]), AVERAGE[kind][1] * AGES[-1] * size)
    fixes = {"new": NONE, "worn": NONE, "average": average, "self": fix, "true": worn}
    falls = [[walk(name, body, NONE if a[:3] == "new" else worn, fixes[a.rstrip("+")], seed * 100 + 50 + i, p, stiffer=STIFFER if a[-1] == "+" else 1.0)[0] is not None for a in ARMS] for i, p in enumerate(PUSHES)]
    return {"name": name, "seed": seed, "falls": falls, "stumbles": stumbles, "true": [worn[0].tolist(), (worn[1] / size).tolist()], "read": [fix[0].tolist(), (fix[1] / size).tolist()]}


if __name__ == "__main__":
    kind, robots, workers, names = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:] or list(brains.BRAINS)
    with Pool(workers) as pool:
        each = dict(zip(brains.BRAINS, pool.map(quiet, brains.BRAINS), strict=True))
        torque = {r: np.mean([q for n, q in each.items() if brains.BRAINS[n].robot == r], 0) for r in brains.BODY}
        lives = pool.map(life, [(n, FIRST + s, kind, torque[brains.BRAINS[n].robot]) for s in range(robots) for n in names], chunksize=1)
    with open(f"data/layer-{kind}-{FIRST}-{robots}.json", "w") as f:
        json.dump(lives, f)
    print(f"{'falls of ' + str(robots * len(PUSHES)):14}", *(f"{a:>8}" for a in ARMS), "   strength r, friction r; stumbles")
    for n in [*names, None]:
        mine = [x for x in lives if n in (None, x["name"])]
        r = [np.corrcoef(*(np.ravel([x[k][i] for x in mine]) for k in ("true", "read")))[0, 1] for i in (0, 1)]
        print(f"{n or 'all':14}", *(f"{v:8}" for v in np.sum([x["falls"] for x in mine], (0, 1))), f"   {r[0]:.2f} {r[1]:.2f}; {sum(x['stumbles'] for x in mine)}")
