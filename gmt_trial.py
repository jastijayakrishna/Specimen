"""Practice only, exploratory: does the frozen GMT controller (Chen et al., arXiv 2506.14770) fall more on worn G1s, and does Specimen's correction help?

The legs wear as in Stage AG (strength and friction, no gear play, no temperature). The correction is given the true wear: reading it is not tested.
    python gmt_trial.py data/gmt [workers] [age]"""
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

from robot import ageing

LEGS, SECONDS, ROBOTS = 12, 10.0, 24
MOTIONS, PUSHES, ARMS = ("basic_walk", "walk_stand", "dance"), (0.0, 1.0), ("new", "worn", "corrected")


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
    sys.modules["mujoco_viewer"] = types.SimpleNamespace(MujocoViewer=Blind)
    sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda x, **_: x)
    pickle.load = lambda f, **_: Arrays(f).load()
    os.chdir(folder)
    sys.path.append(os.getcwd())
    torch.set_num_threads(1)
    sys.stdout = open(os.devnull, "w")


def trial(task):
    """When it fell (s, or None), and each leg joint's mean |torque| from second 2 on."""
    import sim2sim
    motion, push, arm, seed, age, quiet = task
    env = sim2sim.HumanoidEnv("assets/pretrained_checkpoints/pretrained.pt", f"assets/motions/{motion}.pkl", device="cpu")
    env.sim_duration = SECONDS
    rng = np.random.default_rng([seed, 1])
    when, way, noise = int(1000 * rng.uniform(3, 5)), rng.uniform(0, 2 * np.pi), np.random.default_rng([seed, 2])
    loss = friction = np.zeros(LEGS)
    if arm != "new":
        wear = ageing.life(np.random.default_rng([seed, 0]), "g1", quiet, seed)["wear"]
        loss, friction = age * np.array(wear["strength"]), age * np.array(wear["friction"]) * quiet
    left, limit, felt, n = np.maximum(1 - loss, 0.05), env.torque_limits[:LEGS], [], 0
    env.model.dof_frictionloss[6 : 6 + LEGS] += friction

    def step(m, d):
        nonlocal n
        u = d.ctrl[:LEGS].copy()
        if arm == "corrected":
            speed = d.qvel[6 : 6 + LEGS] + noise.uniform(-ageing.SPEED_NOISE, ageing.SPEED_NOISE, LEGS)
            u = (u + ageing.FEED * friction * ageing.direction(speed, u, ageing.FEED * friction)) / np.maximum(left, ageing.WEAKEST)
        d.ctrl[:LEGS] = np.clip(u, -limit, limit) * left
        if n == when:
            d.qvel[:2] += push * np.array([np.cos(way), np.sin(way)])
        if n > 2000:
            felt.append(np.abs(d.ctrl[:LEGS]))
        mujoco.mj_step(m, d)
        n += 1
        if d.qpos[2] < 0.45 or 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2) < 0.3:
            raise Fell

    sim2sim.mujoco = types.SimpleNamespace(**{**vars(mujoco), "mj_step": step})
    try:
        env.run()
    except Fell:
        return n / 1000, None
    return None, np.mean(felt, 0).tolist()


if __name__ == "__main__":
    folder, workers, age = sys.argv[1], int((sys.argv + ["14"])[2]), float((sys.argv + ["", "1.5"])[3] if len(sys.argv) > 3 else 1.5)
    out = os.path.abspath(f"data/gmt-trial-{age:g}.json")
    with Pool(workers, start, (folder,)) as pool:
        quiet = pool.apply(trial, (("basic_walk", 0.0, "new", 0, 0.0, None),))[1]
        print("quiet torque (N m):", np.round(quiet, 1).tolist(), flush=True)
        cases = list(product(MOTIONS, PUSHES, ARMS))
        falls = pool.map(trial, [(*c, s, age, quiet) for c in cases for s in range(ROBOTS)], chunksize=1)
    table = {f"{m} push {p:g} {a}": [f[0] for f in falls[i * ROBOTS : (i + 1) * ROBOTS]] for i, (m, p, a) in enumerate(cases)}
    with open(out, "w") as f:
        json.dump({"quiet": quiet, "fell_at": table}, f)
    for m, p in product(MOTIONS, PUSHES):
        print(f"{m:11} push {p:g} m/s:", ", ".join(f"{a} {sum(t is not None for t in table[f'{m} push {p:g} {a}'])}/{ROBOTS}" for a in ARMS))
