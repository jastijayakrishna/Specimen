"""Closed-loop pilot with a camera policy, start to finish, for a machine with a GPU (Colab).

  python -m experiments.step1_detect.camera_pilot --out /content/pilot --mirror /content/drive/MyDrive/catch/camera_pilot

Stages, each skipped when its output already exists, so a run that was cut off can simply be started again:
  1. get ManiSkill's source at the pinned commit (the policy recipe lives there);
  2. check that camera images render, and fall back to CPU rendering if the GPU renderer does not start;
  3. convert demos to the policy's control mode with camera images (CPU simulator);
  4. train the camera Diffusion Policy, then run the demo gate: at least 60% success on 100 gate episodes;
  5. record the pilot's runs with the recorder: train, calib, clean, drop, bump.

Everything runs on the CPU simulator; the GPU trains the policy, runs it, and renders the camera.
After every stage the output folder is copied to --mirror. The detectors are scored afterwards on the
laptop: python -m experiments.step1_detect.policy_eval <job> --data <episodes folder>.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from catch.laptop import software_vulkan
from catch.world import PINS

DEMOS = Path.home() / ".maniskill" / "demos"
GATE = 0.6


def run(cmd, log: Path, env=None, cwd=None) -> int:
    """Run a command, showing its output and keeping it in a log file."""
    cmd = [str(c) for c in cmd]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    shown = 0.0
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd)
        for line in proc.stdout:
            progress = "it/s" in line or "s/it" in line           # a progress bar redraws many times a second
            if "arning" in line or not line.strip() or (progress and time.time() - shown < 60):
                continue
            if progress:
                shown = time.time()
            f.write(line)
            print(line, end="", flush=True)
        return proc.wait()


class Pilot:
    def __init__(self, args):
        self.a = args
        self.out, self.mirror = Path(args.out), Path(args.mirror) if args.mirror else None
        if self.mirror and self.mirror.exists() and not self.out.exists():
            shutil.copytree(self.mirror, self.out)                       # pick up where an earlier run stopped
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "pilot.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"job": args.job, "gate": {}}
        self.env = dict(os.environ)
        self.step0 = json.loads(Path(args.step0).read_text())[args.job]

    def save(self, **update):
        self.state.update(update)
        self.state_path.write_text(json.dumps(self.state, indent=1))
        if self.mirror:
            shutil.copytree(self.out, self.mirror, dirs_exist_ok=True)

    def script(self, name, *rest, log, env=None):
        return run([sys.executable, "-m", f"experiments.step1_detect.{name}", *rest], self.out / "logs" / f"{log}.log", env=env or self.env)

    # ------------------------------------------------------------------ stages
    def source(self):
        repo = Path(self.a.maniskill)
        if not (repo / "examples").exists():
            if run(["git", "clone", "-q", "https://github.com/haosulab/ManiSkill", repo], self.out / "logs" / "clone.log"):
                raise SystemExit("could not clone ManiSkill")
        if run(["git", "-C", repo, "checkout", "-q", PINS["maniskill_git"]], self.out / "logs" / "checkout.log"):
            raise SystemExit("could not check out the pinned ManiSkill commit")

    def rendering(self):
        """Decide between GPU rendering and the CPU fallback by trying to render."""
        def probe(env):
            result = self.out / "checks" / "render.json"
            result.unlink(missing_ok=True)
            self.script("check_colab", "render", "--backend", "physx_cpu", "--num-envs", 1, "--steps", 20,
                        "--out", self.out / "checks", log="render", env=env)
            return json.loads(result.read_text()) if result.exists() else {"error": "no result"}

        if self.env.get("CATCH_SOFTWARE_RENDERING") != "1":
            first = probe(self.env)
            if "error" not in first:
                return self.save(rendering="gpu", render_check=first)
            print("GPU rendering did not start; falling back to CPU rendering.", flush=True)
            self.state["gpu_render_error"] = first["error"][-800:]       # kept, so the reason can be read afterwards
            try:
                self.env.update({"CATCH_SOFTWARE_RENDERING": "1", "VK_ICD_FILENAMES": software_vulkan()})
            except RuntimeError as err:
                self.save(rendering="failed", render_check=first)
                raise SystemExit(f"GPU rendering failed and CPU rendering is not available: {err}")
        second = probe(self.env)
        if "error" in second:
            self.save(rendering="failed", render_check=second)
            raise SystemExit("camera rendering does not work here: " + second["error"][-300:])
        self.save(rendering="cpu", render_check=second)

    def demos(self):
        mode, need = self.step0["control_mode"], max(self.a.demo_counts)
        folder = DEMOS / self.a.job / "motionplanning"
        target = folder / f"trajectory.rgb.{mode}.physx_cpu.json"
        if target.exists() and len(json.loads(target.read_text())["episodes"]) >= need:
            return
        if not folder.exists():
            run([sys.executable, "-m", "mani_skill.utils.download_demo", self.a.job], self.out / "logs" / "download.log")
        env = dict(self.env)
        if env.get("CATCH_SOFTWARE_RENDERING") == "1":
            env["CUDA_VISIBLE_DEVICES"] = ""          # ManiSkill's replay tool can't be told to render on the CPU otherwise
        run([sys.executable, "-m", "mani_skill.trajectory.replay_trajectory", "--traj-path", folder / "trajectory.h5",
             "--use-first-env-state", "-c", mode, "-o", "rgb", "--save-traj", "--count", need + max(2, need // 5),
             "-b", "physx_cpu", "--num-envs", min(2, os.cpu_count() or 1)], self.out / "logs" / "demos.log", env=env)
        got = len(json.loads(target.read_text())["episodes"]) if target.exists() else 0
        if got < need:
            raise SystemExit(f"only {got} demos converted, {need} needed; see logs/demos.log")

    def policy_and_gate(self):
        """Train with each demo count in turn until one passes the gate. Returns the folder of its episodes."""
        a, best = self.a, None
        for n in a.demo_counts:
            name = f"{a.job}-d{n}"
            ckpt, episodes = self.out / "policies" / f"{name}.pt", self.out / "episodes" / name
            if not ckpt.exists():
                start = time.time()
                code = self.script("train_policy", a.job, "--demos", n, "--iters", a.iters, "--maniskill", a.maniskill,
                                   "--step0", a.step0, "--name", name, "--save-to", ckpt, *(["--laptop"] if a.laptop else []),
                                   log=f"train-{name}")
                if code or not ckpt.exists():
                    raise SystemExit(f"training failed; see logs/train-{name}.log")
                self.save(**{f"train_seconds_{n}": round(time.time() - start)})
            self.record(name, ckpt, episodes, "gate")
            gate = json.loads((episodes / "summary.json").read_text())["gate"]
            rate = gate["succeeded"] / gate["episodes"]
            self.state["gate"][str(n)] = {"episodes": gate["episodes"], "succeeded": gate["succeeded"], "rate": round(rate, 3)}
            self.save()
            print(f"gate with {n} demos: {gate['succeeded']} of {gate['episodes']} succeeded", flush=True)
            if best is None or rate > best[0]:
                best = (rate, name, ckpt, episodes)
            if rate >= GATE:
                break
        rate, name, ckpt, episodes = best
        self.save(policy=name, passed_gate=bool(rate >= GATE))
        return name, ckpt, episodes

    def record(self, name, ckpt, episodes, sets):
        a = self.a
        code = self.script("policy_record", a.job, "--policy", "camera", "--ckpt", ckpt, "--maniskill", a.maniskill,
                           "--step0", a.step0, "--out", episodes, "--sets", sets,
                           *(["--count", a.count] if a.count else []), *(["--laptop"] if a.laptop else []),
                           log=f"record-{name}-{sets.replace(',', '-')}")
        if code:
            raise SystemExit(f"recording failed; see logs/record-{name}-*.log")
        if self.mirror:
            shutil.copytree(self.out, self.mirror, dirs_exist_ok=True)

    def main(self):
        start = time.time()
        self.source()
        self.rendering()
        self.demos()
        name, ckpt, episodes = self.policy_and_gate()
        if not self.state["passed_gate"]:
            print("No policy passed the 60% gate. Recording the best one anyway: its failures are still data.", flush=True)
        for sets in ("train,calib", "clean", "drop", "bump"):            # in pieces, so progress reaches the mirror
            self.record(name, ckpt, episodes, sets)
        self.save(finished=True, total_seconds=round(time.time() - start),
                  summary=json.loads((episodes / "summary.json").read_text()))
        print(json.dumps(self.state, indent=1))
        print(f"\nDone. Episodes are in {episodes}" + (f" and mirrored to {self.mirror}" if self.mirror else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="PickCube-v1")
    ap.add_argument("--out", default="/content/pilot")
    ap.add_argument("--mirror", default=None, help="copy the output here after every stage (a Google Drive folder)")
    ap.add_argument("--maniskill", default="/content/ManiSkill")
    ap.add_argument("--step0", default="experiments/step1_detect/results/check_demos.json")
    ap.add_argument("--demo-counts", type=int, nargs="+", default=[50],
                    help="tried in order until one passes the gate; the full study uses 10 25 50 (spec 4.2)")
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--count", type=int, default=None, help="episodes per set, for a quick trial")
    ap.add_argument("--laptop", action="store_true")
    Pilot(ap.parse_args()).main()
