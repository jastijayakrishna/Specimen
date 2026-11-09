"""Replay ManiSkill's recorded demos on the CPU simulator with the recorder attached."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from catch.world import JOBS

DEMO_ROOT = Path.home() / ".maniskill" / "demos"
HOLD_STEPS = 20     # keep the last command for 1 s after the demo ends


class Demos:
    def __init__(self, job: str):
        folder = DEMO_ROOT / job / JOBS[job].demo_source
        self.h5 = h5py.File(folder / "trajectory.h5", "r")
        meta = json.loads((folder / "trajectory.json").read_text())
        self.episodes = meta["episodes"]
        self.control_mode = meta["env_info"]["env_kwargs"]["control_mode"]

    def __len__(self):
        return len(self.episodes)

    def actions(self, i):
        return np.asarray(self.h5[f"traj_{self.episodes[i]['episode_id']}"]["actions"], dtype=np.float32)

    def first_state(self, i):
        g = self.h5[f"traj_{self.episodes[i]['episode_id']}"]["env_states"]
        return {kind: {name: torch.from_numpy(np.asarray(v[0:1], dtype=np.float32)) for name, v in g[kind].items()}
                for kind in g}


def reset_to_demo(env, demos: Demos, i: int):
    """Put the env in demo i's first state.

    The scene is rebuilt on every reset. Without that, PhysX keeps contact caches from
    the previous episode and two replays of the same demo differ (measured in step 0L);
    with it they are bit-identical.
    """
    ep = demos.episodes[i]
    options = dict(ep["reset_kwargs"].get("options") or {})
    options["reconfigure"] = True
    env.reset(seed=ep["episode_seed"], options=options)
    env.unwrapped.set_state_dict(demos.first_state(i))


def replay(env, rec, demos: Demos, i: int, mishap=None, hold_steps=HOLD_STEPS) -> dict:
    """Replay demo i open-loop and return the recorded episode."""
    reset_to_demo(env, demos, i)
    rec.start()
    env.unwrapped._before_simulation_step = (lambda: mishap.before_physics_step(rec)) if mishap else (lambda: None)
    actions = demos.actions(i)
    for k in range(len(actions) + hold_steps):
        a = actions[min(k, len(actions) - 1)]
        if mishap:
            mishap.before_control_step(rec, k)
        _, _, _, _, info = env.step(a)
        rec.on_control_step(a, info)
    out = rec.episode()
    out["demo_len"] = np.int32(len(actions))
    if mishap:
        out.update(mishap.log())
    return out
