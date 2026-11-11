"""Train one job's camera Diffusion Policy with ManiSkill's own train_rgbd.py at the pinned commit, unchanged.

  python -m experiments.step1_detect.train_policy PickCube-v1 --demos 50 --maniskill /content/ManiSkill --save-to OUT/policy.pt

What is added around the recipe:
- Its own evaluation is switched off. With gymnasium 1.x its CPU-simulator evaluation loop crashes (it
  expects the old `final_info` key); experiments/step1_detect/policy_record.py evaluates the policy instead, by the spec's rule.
- The final weights are always saved (the recipe saves only at a best evaluation or at --save_freq).
- With CATCH_SOFTWARE_RENDERING=1 ManiSkill renders with the CPU (catch/laptop.py).
- With --laptop a thermal guard (catch/thermal.py) rests after every training step so the GPU settles near
  --target, and stops the run at --pause-at until it has cooled.

The control mode and time limit come from step 0 (experiments/step1_detect/results/check_demos.json).
"""
import argparse
import json
import os
import runpy
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

from catch.demos import fills_a_batch
from catch.laptop import setup_rendering
from catch.thermal import ThermalGuard

DEMOS = Path.home() / ".maniskill" / "demos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--demos", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--maniskill", default=str(Path.home() / "work" / "ManiSkill"), help="ManiSkill source at the pinned commit")
    ap.add_argument("--step0", default="experiments/step1_detect/results/check_demos.json")
    ap.add_argument("--name", default=None)
    ap.add_argument("--save-to", default=None, help="copy the final weights here, with a .json summary beside them")
    ap.add_argument("--laptop", action="store_true", help="keep the GPU cool with the thermal guard")
    ap.add_argument("--target", type=float, default=79.0, help="laptop: GPU temperature (C) the run settles at")
    ap.add_argument("--pause-at", type=float, default=84.0)
    ap.add_argument("--band", type=float, default=3.0, help="laptop: the rest shrinks once the GPU is this far below --target")
    args = ap.parse_args()

    job = json.loads(Path(args.step0).read_text())[args.job]
    mode, limit = job["control_mode"], job["time_limit_steps"]
    demo = DEMOS / args.job / "motionplanning" / f"trajectory.rgb.{mode}.physx_cpu.h5"
    name = args.name or f"{args.job}-d{args.demos}"
    baseline = Path(args.maniskill) / "examples" / "baselines" / "diffusion_policy"
    save_to = Path(args.save_to).resolve() if args.save_to else None

    lengths = [int(e["elapsed_steps"]) for e in json.loads(demo.with_suffix(".json").read_text())["episodes"][:args.demos]]
    if len(lengths) < args.demos or not fills_a_batch(lengths):
        raise SystemExit(f"{len(lengths)} demos with {sum(lengths)} steps in {demo.name}: not enough to train on. "
                         "The recipe needs the demos asked for, and at least one full batch of 256 samples.")

    setup_rendering()
    guard = ThermalGuard(target=args.target, pause_at=args.pause_at, band=args.band) if args.laptop else None
    if guard:
        import torch.optim as optim
        plain_step = optim.AdamW.step

        def guarded_step(self, *a, **kw):
            guard.wait()
            return plain_step(self, *a, **kw)

        optim.AdamW.step = guarded_step

    sys.path.insert(0, str(baseline))
    import diffusion_policy.evaluate
    diffusion_policy.evaluate.evaluate = lambda *a, **kw: defaultdict(list)     # no evaluation inside training

    sys.argv = ["train_rgbd.py", "--env-id", args.job, "--demo-path", str(demo), "--control-mode", mode,
                "--sim-backend", "physx_cpu", "--num-demos", str(args.demos), "--max_episode_steps", str(limit),
                "--total_iters", str(args.iters), "--obs-mode", "rgb", "--eval_freq", str(args.iters),
                "--num_eval_envs", "1", "--no-capture-video", "--save_freq", str(args.iters - 1), "--exp-name", name]
    os.chdir(baseline)
    start = time.time()
    runpy.run_path("train_rgbd.py", run_name="__main__")
    checkpoint = baseline / "runs" / name / "checkpoints" / f"{args.iters - 1}.pt"
    summary = {"job": args.job, "demos": args.demos, "iters": args.iters, "control_mode": mode, "time_limit_steps": limit,
               "wall_seconds": round(time.time() - start), "checkpoint": str(checkpoint)}
    if guard:
        summary.update({"paused_seconds": round(guard.paused_seconds), "eased_seconds": round(guard.eased_seconds),
                        "pauses": guard.pauses, "hottest_gpu_c": guard.hottest})
    if save_to:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(checkpoint, save_to)
        save_to.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
