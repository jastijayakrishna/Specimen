"""Train one job's camera Diffusion Policy on the laptop's GPU, gently. Run inside WSL.

  python scripts/train_policy_laptop.py PickCube-v1 --demos 10

This runs ManiSkill's own train_rgbd.py at the pinned commit, unchanged. Two things are added around it:
- ManiSkill renders the evaluation camera with the CPU (catch/laptop.py); PyTorch keeps the GPU.
- A thermal guard (catch/thermal.py) adds a rest after every training step, sized so the GPU settles
  near --target, and stops the run at --pause-at until it has cooled.
- The script's own evaluation is switched off. With gymnasium 1.x its CPU-simulator evaluation loop fails
  (it expects the old `final_info` key), and scripts/policy_record.py evaluates the policy instead.

The final weights are saved as runs/<name>/checkpoints/<iters-1>.pt in ManiSkill's baseline folder.
The control mode and time limit come from step 0 (results/step0_demos.json).
"""
import argparse
import json
import os
import runpy
import sys
import time
from collections import defaultdict
from pathlib import Path

from catch.laptop import use_software_rendering
from catch.thermal import ThermalGuard

DEMOS = Path.home() / ".maniskill" / "demos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--demos", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--maniskill", default=str(Path.home() / "work" / "ManiSkill"), help="ManiSkill source at the pinned commit")
    ap.add_argument("--step0", default="results/step0_demos.json")
    ap.add_argument("--name", default=None)
    ap.add_argument("--target", type=float, default=79.0, help="GPU temperature (C) the run settles at")
    ap.add_argument("--pause-at", type=float, default=84.0)
    args = ap.parse_args()

    job = json.loads(Path(args.step0).read_text())[args.job]
    mode, limit = job["control_mode"], job["time_limit_steps"]
    demo = DEMOS / args.job / "motionplanning" / f"trajectory.rgb.{mode}.physx_cpu.h5"
    name = args.name or f"{args.job}-d{args.demos}"
    out = Path(args.maniskill) / "examples" / "baselines" / "diffusion_policy"

    use_software_rendering()
    guard = ThermalGuard(target=args.target, pause_at=args.pause_at)
    import torch.optim as optim
    plain_step = optim.AdamW.step

    def guarded_step(self, *a, **kw):
        guard.wait()
        return plain_step(self, *a, **kw)

    optim.AdamW.step = guarded_step

    sys.path.insert(0, str(out))
    import diffusion_policy.evaluate
    diffusion_policy.evaluate.evaluate = lambda *a, **kw: defaultdict(list)     # no evaluation inside training

    sys.argv = ["train_rgbd.py", "--env-id", args.job, "--demo-path", str(demo), "--control-mode", mode,
                "--sim-backend", "physx_cpu", "--num-demos", str(args.demos), "--max_episode_steps", str(limit),
                "--total_iters", str(args.iters), "--obs-mode", "rgb", "--eval_freq", str(args.iters),
                "--num_eval_envs", "1", "--no-capture-video",
                "--save_freq", str(args.iters - 1), "--exp-name", name]
    os.chdir(out)
    start = time.time()
    runpy.run_path("train_rgbd.py", run_name="__main__")
    summary = {"job": args.job, "demos": args.demos, "iters": args.iters, "control_mode": mode, "time_limit_steps": limit,
               "wall_seconds": round(time.time() - start), "paused_seconds": round(guard.paused_seconds), "eased_seconds": round(guard.eased_seconds),
               "pauses": guard.pauses, "hottest_gpu_c": guard.hottest,
               "checkpoint": str(out / "runs" / name / "checkpoints" / f"{args.iters - 1}.pt")}
    (out / "runs" / name / "laptop_run.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
