"""Closed-loop runs of a policy with the recorder attached, and the PPO policies ManiSkill ships.

A policy here is anything with:
- `policy(obs)`: the next actions to carry out, as an array (n, action size);
- `policy.reset(seed)`: called once before each run.

The shipped PPO policies read the simulator's state (including the object's pose), need no camera and no
GPU, and run on the CPU simulator. The camera policy of spec 4.2 is in catch/camera_policy.py.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

DEMO_ROOT = Path.home() / ".maniskill" / "demos"
MODE = "pd_joint_delta_pos"     # the one shipped control mode that also runs on Windows
HOLD_STEPS = 20                 # success must hold for 1 s (spec 4.1)


class PPOPolicy:
    """The policy's mean action as a function of the state: three tanh layers of 256, read from the checkpoint."""

    def __init__(self, job: str, mode: str = MODE):
        ckpt = torch.load(DEMO_ROOT / job / "rl" / f"ppo_{mode}_ckpt.pt", map_location="cpu")
        layers = []
        for i in (0, 2, 4, 6):
            weight, bias = ckpt[f"actor_mean.{i}.weight"], ckpt[f"actor_mean.{i}.bias"]
            linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
            linear.weight.data, linear.bias.data = weight, bias
            layers += [linear, torch.nn.Tanh()]
        self.actor = torch.nn.Sequential(*layers[:-1]).eval()

    def reset(self, seed: int):
        pass

    def __call__(self, obs) -> np.ndarray:
        with torch.no_grad():
            return self.actor(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)).numpy()


def load_ppo_actor(job: str, mode: str = MODE) -> PPOPolicy:
    return PPOPolicy(job, mode)


def make_policy_env(job: str, mode: str = MODE):
    """One CPU-simulated env that reports the state the PPO policy was trained on. No time limit of its own."""
    import mani_skill.envs  # noqa: F401
    return gym.make(job, obs_mode="state", control_mode=mode, sim_backend="physx_cpu", max_episode_steps=100_000)


def rollout(env, rec, policy, seed: int, limit: int, mishap=None, hold_steps: int = HOLD_STEPS) -> dict:
    """Run the policy from a seeded start until success has held for 1 s or `limit` control steps have passed."""
    obs, _ = env.reset(seed=seed, options={"reconfigure": True})     # rebuilt scene: runs repeat exactly (A10)
    policy.reset(seed)
    rec.start()
    env.unwrapped._before_simulation_step = (lambda: mishap.before_physics_step(rec)) if mishap else (lambda: None)
    held = steps = 0
    while steps < limit and held < hold_steps:
        for action in policy(obs):
            if mishap:
                mishap.before_control_step(rec, steps)
            obs, _, _, _, info = env.step(action)
            rec.on_control_step(action, info)
            steps += 1
            held = held + 1 if bool(np.asarray(info["success"]).reshape(-1)[0]) else 0
            if steps >= limit or held >= hold_steps:
                break
    out = rec.episode()
    out.update({"ok": np.bool_(held >= hold_steps), "steps": np.int32(steps), "seed": np.int64(seed)})
    if mishap:
        out.update(mishap.log())
    return out
