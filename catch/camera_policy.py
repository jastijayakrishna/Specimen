"""The camera Diffusion Policy of spec 4.2, run in closed loop with the recorder.

The network and the observation pipeline are ManiSkill's own, imported from its baseline folder at the
pinned commit: the env is wrapped exactly as the recipe's evaluation wraps it, and actions come from the
recipe's `Agent.get_action`. Only the loop around them is ours (catch.policy.rollout), so that every
physics step is recorded and mishaps can be injected.
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


class CameraPolicy:
    """policy(obs) returns the next few actions; policy.env is the env it must be run in."""

    def __init__(self, job: str, mode: str, checkpoint, maniskill, device=None):
        baseline = Path(maniskill) / "examples" / "baselines" / "diffusion_policy"
        if str(baseline) not in sys.path:
            sys.path.insert(0, str(baseline))
        import mani_skill.envs  # noqa: F401
        import train_rgbd                                    # ManiSkill's script: Args and Agent
        from mani_skill.utils.wrappers import CPUGymWrapper, FrameStack
        from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper

        args = train_rgbd.Args()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Same env settings and wrappers as the recipe's evaluation. Our own loop enforces the time limit.
        env = gym.make(job, reconfiguration_freq=1, control_mode=mode, reward_mode="sparse", obs_mode="rgb",
                       render_mode="rgb_array", human_render_camera_configs=dict(shader_pack="default"),
                       sim_backend="physx_cpu", max_episode_steps=100_000)
        env = FlattenRGBDObservationWrapper(env)
        env = FrameStack(env, num_stack=args.obs_horizon)
        self.env = CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)
        spaces = gym.vector.SyncVectorEnv([lambda: self.env])      # the Agent reads its sizes from a vector env
        self.agent = train_rgbd.Agent(spaces, args).to(self.device)
        self.agent.load_state_dict(torch.load(checkpoint, map_location=self.device)["ema_agent"])
        self.agent.eval()

    def reset(self, seed: int):
        """The policy draws random noise for every action chunk; seeding it makes a run repeatable."""
        torch.manual_seed(seed)

    def __call__(self, obs) -> np.ndarray:
        batch = {k: torch.as_tensor(np.asarray(v))[None].to(self.device) for k, v in obs.items()}
        return self.agent.get_action(batch)[0].cpu().numpy()
