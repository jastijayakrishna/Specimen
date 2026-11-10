"""Closed-loop pilot, part 1: record a reacting policy on one practice job, with and without mishaps.

The policy is the PPO policy ManiSkill ships with the job's demos (catch/policy.py). CPU simulator, no GPU.

Usage: uv run python scripts/policy_record.py PickCube-v1
Writes data/policy/<job>/<set>_<i>.npz and skips files that already exist.

The clean, drop and bump sets start from the same seeds, so each mishap run has a clean twin.
"""
import sys
import time
from pathlib import Path

import numpy as np

from catch.policy import load_ppo_actor, make_policy_env, rollout
from catch.record import Recorder
from catch.stress.mishaps import Bump, Drop
from catch.thermal import ThermalGuard
from catch.world import JOBS, seed

LIMIT = 100       # control steps: twice the length of the policy's own demos (spec 4.1)
# set name: (seed range it draws from, episodes)
SETS = {"train": ("det_train", 100), "calib": ("calib", 100),
        "clean": ("practice", 300), "drop": ("practice", 300), "bump": ("practice", 300)}
MISHAPS = {"drop": Drop, "bump": Bump}


def main(job):
    out = Path("data/policy") / job
    out.mkdir(parents=True, exist_ok=True)
    env, actor = make_policy_env(job), load_ppo_actor(job)
    # CPU work only. The GPU's sensor still reads about 80 C while the CPU is busy, so the guard is set to
    # step in only near the 87 C throttle point.
    rec, guard = Recorder(env), ThermalGuard(target=84.0, pause_at=86.0, resume_at=82.0)
    t0, done = time.time(), 0
    for name, (use, count) in SETS.items():
        if name == "drop" and not JOBS[job].grasp:
            continue
        for i in range(count):
            path = out / f"{name}_{i}.npz"
            if path.exists():
                continue
            guard.wait()
            s = seed(use, job, i)
            mishap = MISHAPS[name](np.random.default_rng(s + 1)) if name in MISHAPS else None
            e = rollout(env, rec, actor, s, LIMIT, mishap=mishap)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **e)
            tmp.replace(path)
            done += 1
            if done % 100 == 0:
                print(f"{job} {name} {i}: {done} episodes, {time.time() - t0:.0f} s, GPU at most {guard.hottest} C, "
                      f"rested {guard.eased_seconds + guard.paused_seconds:.0f} s", flush=True)
    env.close()
    print(f"{job}: finished, {done} new episodes in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
