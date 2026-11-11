"""Step 0 on the GPU simulator. Each check is its own run and writes its own JSON file.

  python -m experiments.step1_detect.check_colab torque       --out OUT_DIR
  python -m experiments.step1_detect.check_colab determinism  --out OUT_DIR
  python -m experiments.step1_detect.check_colab render       --out OUT_DIR
  python -m experiments.step1_detect.check_colab train        --out OUT_DIR

torque, determinism and render also run on the CPU simulator with `--backend physx_cpu --num-envs 1`,
which is how they were tested before Colab. train needs the GPU simulator (see check_train).
The demo replay check is experiments/step1_detect/check_demos.py --gpu.
"""
import argparse
import json
import platform
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from catch.laptop import setup_rendering
from catch.world import PINS

DEMOS = Path.home() / ".maniskill" / "demos"


def check_torque(args):
    from catch.sense.checks import torque_readout_check
    return torque_readout_check(args.backend, args.num_envs)


def check_determinism(args):
    """Run the same seeded episode twice, with contact, and compare every state number."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch

    def run():
        env = gym.make("PickCube-v1", obs_mode="none", control_mode="pd_ee_delta_pos", sim_backend=args.backend,
                       num_envs=args.num_envs)
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        robot = env.unwrapped.agent.robot
        names = [link.name for link in robot.links]
        states, contact = [], 0.0
        for k in range(60):
            action = np.tile([0.0, 0.0, -1.0, 1.0], (args.num_envs, 1))        # press the hand down onto the table
            if k >= 25:
                action = rng.uniform(-1, 1, size=(args.num_envs, 4))           # then move and grip at random
            env.step(torch.from_numpy(action.astype(np.float32)))
            states.append(env.unwrapped.get_state().cpu().numpy().copy())
            contact = max(contact, float(torch.linalg.norm(robot.get_net_contact_forces(names), dim=-1).sum(dim=-1).max()))
        env.close()
        return np.array(states), contact

    (a, contact), (b, _) = run(), run()
    return {"backend": args.backend, "num_envs": args.num_envs, "control_steps": int(a.shape[0]),
            "largest_contact_force_n": round(contact, 1),
            "bit_identical": bool(np.array_equal(a, b)), "largest_difference": float(np.abs(a - b).max()),
            "robots_differ_from_each_other": bool(args.num_envs > 1 and not np.array_equal(a[:, 0], a[:, 1]))}


def check_render(args):
    """Camera observations: do they render, at what size, and how fast?"""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch

    env = gym.make("PickCube-v1", obs_mode="rgb", control_mode="pd_ee_delta_pos", sim_backend=args.backend,
                   num_envs=args.num_envs)
    obs, _ = env.reset(seed=0)
    start = time.time()
    for _ in range(args.steps):
        action = np.random.uniform(-1, 1, size=(args.num_envs, 4)).astype(np.float32)
        obs, *_ = env.step(torch.from_numpy(action))
    took = time.time() - start
    cameras = {name: list(cam["rgb"].shape) for name, cam in obs["sensor_data"].items()}
    env.close()
    return {"backend": args.backend, "num_envs": args.num_envs, "robot_steps_per_s": round(args.num_envs * args.steps / took),
            "cameras": cameras}


def run(cmd, cwd=None):
    done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    return done.returncode, (done.stdout + "\n" + done.stderr)


def check_train(args):
    """Time the camera Diffusion Policy recipe (ManiSkill's own script at the pinned commit) on PickCube.

    The script evaluates on --backend. With gymnasium 1.x its CPU-simulator evaluation loop crashes
    (it expects the old `final_info` key), so this check runs as written only on the GPU simulator.
    On the laptop the recipe was run through experiments/step1_detect/train_policy_laptop.py instead.
    """
    repo = Path(args.work) / "ManiSkill"
    if not repo.exists():
        code, log = run(["git", "clone", "-q", "https://github.com/haosulab/ManiSkill", repo])
        if code:
            return {"error": "clone failed: " + log[-400:]}
    code, log = run(["git", "-C", repo, "checkout", "-q", PINS["maniskill_git"]])
    if code:
        return {"error": "checkout failed: " + log[-400:]}
    if not args.skip_install:
        run([sys.executable, "-m", "pip", "install", "-q", f"diffusers=={PINS['diffusers']}", "tensorboard", "wandb"])
    if not (DEMOS / "PickCube-v1").exists():
        run([sys.executable, "-m", "mani_skill.utils.download_demo", "PickCube-v1"])
    source = DEMOS / "PickCube-v1" / "motionplanning" / "trajectory.h5"
    demo = source.parent / "trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5"
    start = time.time()
    code, log = run([sys.executable, "-m", "mani_skill.trajectory.replay_trajectory", "--traj-path", source,
                     "--use-first-env-state", "-c", "pd_ee_delta_pos", "-o", "rgb", "--save-traj",
                     "--count", args.demos, "-b", "physx_cpu", "--num-envs", 2])
    if not demo.exists():
        return {"error": "demo conversion failed: " + log[-600:]}
    convert_s = round(time.time() - start)
    start = time.time()
    code, log = run([sys.executable, "train_rgbd.py", "--env-id", "PickCube-v1", "--demo-path", demo,
                     "--control-mode", "pd_ee_delta_pos", "--sim-backend", args.backend, "--num-demos", args.demos,
                     "--max_episode_steps", 100, "--total_iters", args.iters, "--obs-mode", "rgb",
                     "--eval_freq", args.iters, "--num_eval_episodes", args.eval_episodes, "--exp-name", "timing",
                     *args.train_extra],
                    cwd=repo / "examples" / "baselines" / "diffusion_policy")
    wall = time.time() - start
    out = {"iters": args.iters, "demos": args.demos, "demo_conversion_seconds": convert_s, "wall_seconds": round(wall),
           "exit_code": code, "log_tail": log[-700:]}
    out.update(training_speed(log, args.iters, wall) if code == 0 else {})
    return out


def training_speed(log: str, iters: int, wall: float) -> dict:
    """Read the training speed from the progress bar's last reading. It shows 'it/s' when fast, 's/it' when slow.

    The script evaluates before the first iteration and after the last one, so the wall time holds two
    evaluations as well as the setup.
    """
    readings = re.findall(r"([\d.]+)(it/s|s/it)", log)
    if not readings:
        return {}
    value, unit = float(readings[-1][0]), readings[-1][1]
    if value <= 0:
        return {}
    rate = value if unit == "it/s" else 1.0 / value
    return {"iters_per_s": round(rate, 3), "projected_hours_for_30k_iters": round(30_000 / rate / 3600, 2),
            "setup_and_two_evals_seconds": round(wall - iters / rate)}


CHECKS = {"torque": check_torque, "determinism": check_determinism, "render": check_render, "train": check_train}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=list(CHECKS))
    ap.add_argument("--out", default="experiments/step1_detect/results/check_colab")
    ap.add_argument("--backend", default="physx_cuda")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100, help="render: control steps to time")
    ap.add_argument("--iters", type=int, default=1000, help="train: iterations to time")
    ap.add_argument("--demos", type=int, default=10, help="train: demos used")
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--work", default="/content", help="train: where ManiSkill's source is cloned")
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--train-extra", nargs=argparse.REMAINDER, default=[], help="train: extra options for train_rgbd.py")
    args = ap.parse_args()

    start = time.time()
    try:
        setup_rendering()                             # the CPU renderer when CATCH_SOFTWARE_RENDERING=1
        res = CHECKS[args.check](args)
    except Exception:
        res = {"error": traceback.format_exc()[-1200:]}
    res.update({"seconds": round(time.time() - start), "python": platform.python_version()})
    try:
        import torch
        res["torch"] = torch.__version__
        res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.check}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
