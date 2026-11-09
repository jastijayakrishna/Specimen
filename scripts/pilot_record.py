"""Feasibility pilot, part 1: record demo replays of one practice job (amendment A4).

Usage: uv run python scripts/pilot_record.py PickCube-v1
Writes data/pilot/<job>/<set>_<demo>.npz and skips files that already exist.
"""
import sys
import time
from pathlib import Path

import numpy as np

from catch.record import Recorder
from catch.replay import Demos, replay
from catch.sim import make_env
from catch.stress.mishaps import Bump, Drop
from catch.world import JOBS, seed

# Fixed split of demo indices, so no demo is used in two sets.
SETS = {"train": range(0, 200), "calib": range(200, 240), "clean": range(240, 340),
        "drop": range(340, 440), "bump": range(440, 540)}


def main(job):
    out = Path("data/pilot") / job
    out.mkdir(parents=True, exist_ok=True)
    env, demos = make_env(job), Demos(job)
    rec = Recorder(env)
    t0, done = time.time(), 0
    for name, indices in SETS.items():
        if name == "drop" and not JOBS[job].grasp:
            continue
        for i in indices:
            path = out / f"{name}_{i}.npz"
            if path.exists():
                continue
            rng = np.random.default_rng(seed("pilot", job, i))
            mishap = {"drop": Drop, "bump": Bump}[name](rng) if name in ("drop", "bump") else None
            e = replay(env, rec, demos, i, mishap=mishap)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **e)
            tmp.replace(path)
            done += 1
            if done % 50 == 0:
                print(f"{job} {name} {i}: {done} episodes, {time.time() - t0:.0f} s", flush=True)
    env.close()
    print(f"{job}: finished, {done} new episodes in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
