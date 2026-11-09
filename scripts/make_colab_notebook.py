"""Write notebooks/step0_colab.ipynb. Edit the cells here, then run this script."""
import json
from pathlib import Path

INTRO = """# Catch step 0 on Colab (GPU simulator)

This notebook has not been run yet: it was written on the laptop, where the GPU simulator is not available. Each cell saves what it measured, so a cell that fails does not lose the others.

**Before running**
1. On the laptop, in the repo folder: `git bundle create catch.bundle catch`
2. Upload `catch.bundle` to Google Drive, in a folder named `catch`.
3. Here: Runtime → Change runtime type → T4 GPU. Then Runtime → Run all.

Results are written to `MyDrive/catch/step0_colab.json`."""

SETUP = """from google.colab import drive
drive.mount('/content/drive')
!rm -rf /content/catch && git clone -q -b catch /content/drive/MyDrive/catch/catch.bundle /content/catch
%cd /content/catch
# Vulkan setup for ManiSkill rendering on Colab (from ManiSkill's own Colab notebooks)
!mkdir -p /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
!wget -q -O /usr/share/vulkan/icd.d/nvidia_icd.json https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/nvidia_icd.json
!wget -q -O /usr/share/glvnd/egl_vendor.d/10_nvidia.json https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/10_nvidia.json
!apt-get -qq install -y --no-install-recommends libvulkan-dev > /dev/null
!pip -q install mani_skill==3.0.1 sapien==3.0.3 h5py
!pip -q install -e . --no-deps
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

IMPORTS = """import glob, json, os, platform, subprocess, sys, time, traceback
import numpy as np, torch, gymnasium as gym
import mani_skill, mani_skill.envs
OUT = '/content/drive/MyDrive/catch/step0_colab.json'
res = {'python': platform.python_version(), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
def save():
    json.dump(res, open(OUT, 'w'), indent=1)
    print(json.dumps(res, indent=1)[-1500:])
save()"""

RENDER = """try:
    env = gym.make('PickCube-v1', obs_mode='rgb', control_mode='pd_ee_delta_pos', sim_backend='physx_cuda', num_envs=64)
    obs, _ = env.reset(seed=0)
    t = time.time()
    for _ in range(100):
        obs, *_ = env.step(torch.from_numpy(env.action_space.sample()))
    res['rgb_env_steps_per_s_64_envs'] = round(64 * 100 / (time.time() - t))
    res['camera_keys'] = {k: list(v['rgb'].shape) for k, v in obs['sensor_data'].items()}
    env.close()
except Exception:
    res['rgb_error'] = traceback.format_exc()[-800:]
save()"""

TORQUE = """try:
    from catch.sense.model import model_for_job
    from catch.sense.observer import coriolis_transpose_times_qd
    env = gym.make('PickCube-v1', obs_mode='none', control_mode='pd_joint_delta_pos', sim_backend='physx_cuda', num_envs=16)
    env.reset(seed=0)
    u = env.unwrapped; robot = u.agent.robot
    rows = {'q': [], 'qd': [], 'tau': [], 'contact': []}
    def hook():
        u.scene._gpu_fetch_all()
        rows['q'].append(robot.get_qpos().cpu().numpy().copy())
        rows['qd'].append(robot.get_qvel().cpu().numpy().copy())
        rows['tau'].append(robot.get_link_incoming_joint_forces().cpu().numpy()[:, 1:8, 3].copy())
        names = [l.name for l in robot.links]
        rows['contact'].append(torch.linalg.norm(robot.get_net_contact_forces(names), dim=-1).sum(dim=-1).cpu().numpy().copy())
    u._after_simulation_step = hook
    for k in range(40):                                   # 2 s of gentle swinging in free space
        a = np.zeros((16, 8), dtype=np.float32)
        a[:, :7] = 0.4 * np.cos(2 * np.pi * k / 20 + np.arange(7))
        a[:, 7] = 1.0
        env.step(torch.from_numpy(a))
    q, qd, tau = (np.array(rows[k], dtype=float) for k in ('q', 'qd', 'tau'))    # (T, envs, .)
    touched = np.array(rows['contact']).max(axis=0) > 0.5
    model, rms = model_for_job('PickCube-v1'), []
    for e in np.flatnonzero(~touched):
        p = model.mass_times(q[:, e], qd[:, e, :7])
        beta = coriolis_transpose_times_qd(model, q[:, e], qd[:, e, :7])
        resid = (p[1:] - p[:-1]) / 0.01 - (tau[1:, e] + 0.5 * (beta[1:] + beta[:-1]))
        rms.append(np.sqrt((resid[5:] ** 2).mean(axis=0)))
    res['gpu_torque_readout'] = {'envs_without_contact': int((~touched).sum()),
        'momentum_balance_rms_nm': np.median(rms, axis=0).round(4).tolist(),
        'pass': bool(np.median(rms, axis=0).max() <= 0.1)}
    env.close()
except Exception:
    res['gpu_torque_readout_error'] = traceback.format_exc()[-800:]
save()"""

REPLAY = """from catch.world import JOBS, PRACTICE, NEW
res.setdefault('demo_replay', {})
for job in PRACTICE + NEW:
    try:
        subprocess.run([sys.executable, '-m', 'mani_skill.utils.download_demo', job], capture_output=True)
        src = os.path.expanduser(f'~/.maniskill/demos/{job}/{JOBS[job].demo_source}')
        traj = sorted(glob.glob(src + '/trajectory*.h5'), key=len)[0]
        entry = {'source': os.path.basename(traj)}
        for backend in ('physx_cuda', 'physx_cpu'):
            cmd = [sys.executable, '-m', 'mani_skill.trajectory.replay_trajectory', '--traj-path', traj,
                   '--use-first-env-state', '-c', 'pd_ee_delta_pos', '-o', 'none', '--save-traj', '--count', '50',
                   '-b', backend, '--allow-failure']
            if backend == 'physx_cpu':
                cmd += ['--num-envs', '2']
            out = subprocess.run(cmd, capture_output=True, text=True)
            made = sorted(glob.glob(src + f'/*pd_ee_delta_pos.{backend}.json'), key=os.path.getmtime)
            if made:
                eps = json.load(open(made[-1]))['episodes']
                rate = float(np.mean([e.get('success', False) for e in eps]))
                entry[backend] = {'replayed': len(eps), 'success_rate': round(rate, 3)}
            else:
                entry[backend] = {'error': (out.stderr or out.stdout)[-400:]}
        res['demo_replay'][job] = entry
    except Exception:
        res['demo_replay'][job] = {'error': traceback.format_exc()[-400:]}
    save()"""

TRAIN = """try:
    from catch.world import PINS
    !rm -rf /content/ManiSkill && git clone -q https://github.com/haosulab/ManiSkill /content/ManiSkill && cd /content/ManiSkill && git checkout -q {PINS['maniskill_git']}
    !cd /content/ManiSkill/examples/baselines/diffusion_policy && pip -q install -e . > /dev/null
    src = os.path.expanduser('~/.maniskill/demos/PickCube-v1/motionplanning')
    !python -m mani_skill.trajectory.replay_trajectory --traj-path {src}/trajectory.h5 --use-first-env-state -c pd_ee_delta_pos -o rgb --save-traj --count 10 -b physx_cpu --num-envs 2 > /dev/null
    demo = src + '/trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5'
    t = time.time()
    !cd /content/ManiSkill/examples/baselines/diffusion_policy && python train_rgbd.py --env-id PickCube-v1 --demo-path {demo} --control-mode pd_ee_delta_pos --sim-backend physx_cpu --num-demos 10 --max_episode_steps 100 --total_iters 1000 --obs-mode rgb --eval_freq 1000 --num_eval_episodes 20 --exp-name timing 2>&1 | tail -5
    took = time.time() - t
    res['dp_training'] = {'iters': 1000, 'seconds': round(took), 'projected_hours_for_30k_iters': round(took * 30 / 3600, 2)}
except Exception:
    res['dp_training_error'] = traceback.format_exc()[-800:]
save()"""

CELLS = [
    ("markdown", INTRO),
    ("code", SETUP),
    ("code", IMPORTS),
    ("markdown", "## 1. Does the GPU simulator run and render, and how fast?"),
    ("code", RENDER),
    ("markdown", "## 2. Is the joint-torque readout the same on the GPU simulator? (amendment A7)\n\n"
                 "On the laptop's CPU simulator, element 3 of each arm link's incoming joint force balances the arm's "
                 "momentum to 0.02 Nm in free motion. This repeats that check here. Pass: at most 0.1 Nm on every joint."),
    ("code", TORQUE),
    ("markdown", "## 3. Do the demos replay on the GPU simulator?\n\nFor each job, 50 demos are replayed in the control "
                 "mode the policy will use, on the GPU simulator and on the CPU simulator. The spec needs at least 90% "
                 "on the GPU simulator."),
    ("code", REPLAY),
    ("markdown", "## 4. How long does one policy take to train?\n\nTrains the camera Diffusion Policy on PickCube for "
                 "1,000 of the planned 30,000 iterations and times it, with ManiSkill's own script at tag v3.0.1."),
    ("code", TRAIN),
    ("markdown", "Done. The results file is in Drive at `catch/step0_colab.json`."),
]


def main():
    cells = []
    for kind, text in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    out = Path("notebooks/step0_colab.ipynb")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out, "with", len(cells), "cells")


if __name__ == "__main__":
    main()
