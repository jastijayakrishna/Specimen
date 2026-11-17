"""Step 0: fix each job's control mode and time limit from its demos (spec 4.1 and step 0).

ManiSkill's replay tool can change a demo's control mode only on the CPU simulator, so the order is
always: convert on the CPU, then replay the converted file on the GPU simulator.

  python -m experiments.step1_detect.check_demos                 # CPU part only (laptop): preliminary choice
  python -m experiments.step1_detect.check_demos --gpu           # CPU part, then the GPU replay (Colab): final choice

A mode is usable when at least 90% of the demos still succeed at every stage that was run.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from catch.demos import MODES, REPLAY_NEED, pick_control_mode, time_limit
from catch.world import JOBS

DEMOS = Path.home() / ".maniskill" / "demos"
WORK = Path("data/step0")


def download(job, run=subprocess.run):
    """Fetch a job's demos, unless they are on disk already. Says why when they do not arrive."""
    if (DEMOS / job).exists():
        return
    done = run([sys.executable, "-m", "mani_skill.utils.download_demo", job], capture_output=True, text=True)
    if not (DEMOS / job).exists():
        raise RuntimeError(f"the demos of {job} did not download: {(done.stderr or done.stdout)[-400:]}")


def link(src: Path, dst: Path):
    """Make dst point at src without copying when the system allows it."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy(src, dst)


def working_copy(job, src: Path) -> Path:
    """The replay tool writes next to its input and names the output after it. A working copy named
    demo.h5 keeps the downloaded files untouched and the output names predictable."""
    folder = WORK / job
    folder.mkdir(parents=True, exist_ok=True)
    link(src, folder / "demo.h5")
    link(src.with_suffix(".json"), folder / "demo.json")
    return folder / "demo.h5"


def episodes(json_path: Path):
    return json.loads(json_path.read_text())["episodes"]


def replay(traj: Path, backend, count, mode, *, convert=False, procs=1, keep_failures=False, by_states=False):
    """Replay `count` demos from `traj`. Returns (summary, path of the saved file or None)."""
    out = traj.parent / f"{traj.name.split('.')[0]}.none.{mode}.{backend}.h5"
    for old in (out, out.with_suffix(".json")):
        old.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "mani_skill.trajectory.replay_trajectory", "--traj-path", str(traj),
           "-o", "none", "--save-traj", "--count", str(count), "-b", backend, "--num-envs", str(procs),
           "--use-env-states" if by_states else "--use-first-env-state"]
    if convert:
        cmd += ["-c", mode]
    if keep_failures:
        cmd += ["--allow-failure"]
    start = time.time()
    done = subprocess.run(cmd, capture_output=True, text=True)
    took = round(time.time() - start)
    if not out.with_suffix(".json").exists():
        return {"error": (done.stderr or done.stdout)[-600:], "seconds": took}, None
    eps = episodes(out.with_suffix(".json"))
    good = sum(bool(e.get("success", False)) for e in eps)
    return {"tried": count, "succeeded": good, "rate": round(good / count, 3), "seconds": took,
            "lengths": [int(e["elapsed_steps"]) for e in eps if e.get("success", False)]}, out


def passed(stage):
    return stage is not None and stage.get("rate", 0.0) >= REPLAY_NEED


def motion_planning_job(job, count, procs, gpu, gpu_envs):
    src = DEMOS / job / "motionplanning" / "trajectory.h5"
    demo = working_copy(job, src)
    entry = {"source": "motionplanning", "source_demos": len(episodes(src.with_suffix(".json"))), "modes": {}}
    for mode in MODES:
        cpu, converted = replay(demo, "physx_cpu", count, mode, convert=True, procs=procs)
        entry["modes"][mode] = {"cpu": cpu}
        if not passed(cpu):
            continue
        if not gpu:
            break
        n = cpu["succeeded"]
        on_gpu, _ = replay(converted, "physx_cuda", n, mode, procs=min(gpu_envs, n), keep_failures=True)
        entry["modes"][mode]["gpu"] = on_gpu
        if passed(on_gpu):
            break
    return entry


def rl_job(job, count, gpu, gpu_envs):
    folder = DEMOS / job / "rl"
    entry = {"source": "rl", "modes": {}}
    for mode in MODES:
        src = folder / f"trajectory.none.{mode}.physx_cuda.h5"
        if not src.exists():
            continue
        eps = episodes(src.with_suffix(".json"))
        good = [e for e in eps if e.get("success", False)]
        entry["source_demos"] = len(eps)
        recorded = {"tried": len(eps), "succeeded": len(good), "rate": round(len(good) / len(eps), 3),
                    "lengths": [int(e["elapsed_steps"]) for e in good[:count]]}
        entry["modes"][mode] = {"recorded_on_gpu": recorded}
        if not gpu:
            break
        demo = working_copy(job, src)
        n = min(count, len(eps))
        # These demos were recorded on the GPU simulator with 1,024 robots at once. Replaying only their
        # actions may drift, so replaying by saved states is measured as well.
        actions, _ = replay(demo, "physx_cuda", n, mode, procs=min(gpu_envs, n), keep_failures=True)
        states, _ = replay(demo, "physx_cuda", n, mode, procs=min(gpu_envs, n), keep_failures=True, by_states=True)
        entry["modes"][mode].update({"gpu": actions, "gpu_by_states": states})
        if passed(actions) or passed(states):
            break
    return entry


def decide(entry, gpu):
    """Add the chosen mode and time limit to a job's entry."""
    stage = "gpu" if gpu else ("cpu" if entry["source"] == "motionplanning" else "recorded_on_gpu")
    rates = {}
    for mode, m in entry["modes"].items():
        best = m.get(stage)
        if gpu and entry["source"] == "rl" and not passed(best):
            best = m.get("gpu_by_states")
        rates[mode] = (best or {}).get("rate", 0.0)
    mode = pick_control_mode(rates)
    entry["control_mode"] = mode
    entry["decided_on"] = "GPU simulator" if gpu else "CPU simulator (preliminary)"
    if mode:
        m = entry["modes"][mode]
        lengths = (m.get("cpu") or m.get("recorded_on_gpu"))["lengths"]
        entry["mean_demo_steps"] = round(sum(lengths) / len(lengths), 1)
        entry["time_limit_steps"] = time_limit(lengths)
        if entry["source"] == "rl" and gpu:
            entry["replay_by"] = "actions" if passed(m.get("gpu")) else "states"
    for m in entry["modes"].values():                 # the lengths were only needed for the time limit
        for stage_result in m.values():
            if isinstance(stage_result, dict):
                stage_result.pop("lengths", None)
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="also replay on the GPU simulator (Linux with an NVIDIA GPU)")
    ap.add_argument("--count", type=int, default=100, help="demos replayed per job and mode")
    ap.add_argument("--procs", type=int, default=min(4, os.cpu_count() or 1), help="CPU processes for converting")
    ap.add_argument("--gpu-envs", type=int, default=64)
    ap.add_argument("--jobs", nargs="*", default=list(JOBS))
    ap.add_argument("--out", default="experiments/step1_detect/results/check_demos.json")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    for job in args.jobs:
        try:
            download(job)
            if JOBS[job].demo_source == "motionplanning":
                entry = motion_planning_job(job, args.count, args.procs, args.gpu, args.gpu_envs)
            else:
                entry = rl_job(job, args.count, args.gpu, args.gpu_envs)
            res[job] = decide(entry, args.gpu)
        except Exception as err:                      # one job failing must not lose the others
            res[job] = {"error": repr(err)[-600:]}
        out.write_text(json.dumps(res, indent=1))
        print(job, json.dumps(res[job]), flush=True)


if __name__ == "__main__":
    main()
