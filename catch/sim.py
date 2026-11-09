"""Thin helpers around ManiSkill's CPU simulator (laptop stage)."""
import gymnasium as gym
import torch

from catch.world import JOBS

torch.set_num_threads(4)   # keep the laptop cool: a few CPU threads, no GPU


def make_env(job: str, control_mode: str | None = "pd_joint_pos"):
    """One CPU-simulated env with no observations and no time limit. None = the job's default control mode."""
    import mani_skill.envs  # noqa: F401  (registers the tasks)
    kwargs = {} if control_mode is None else {"control_mode": control_mode}
    return gym.make(job, obs_mode="none", sim_backend="physx_cpu", max_episode_steps=100_000, **kwargs)


def task_objects(env) -> list:
    """The job's task objects as ManiSkill actors, first-touched first."""
    return [getattr(env.unwrapped, name) for name in JOBS[env.unwrapped.spec.id].objects]


def rigid(actor):
    """The PhysX rigid-body component of a ManiSkill actor (CPU simulator)."""
    import sapien
    return actor._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
