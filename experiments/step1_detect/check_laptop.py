"""Step 0L: validate the sensing pipeline on the laptop's CPU simulator and measure the grip margin.

Writes experiments/step1_detect/results/check_laptop.json. Run: uv run python -m experiments.step1_detect.check_laptop
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sapien

from catch.record import Recorder
from catch.replay import Demos, replay, reset_to_demo
from catch.sense.model import model_for_job
from catch.sense.observer import hand_wrench, momentum_observer
from catch.sim import make_env, rigid, task_objects
from catch.truth import contact_state
from catch.world import OBSERVER_GAIN, PRACTICE, SIM_DT

OUT = Path("experiments/step1_detect/results/check_laptop.json")
G = 9.81


def gpu_temp():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:
        return None


def felt(model, e):
    est = momentum_observer(model, e["q"], e["qd"], e["joint_torque"], SIM_DT, OBSERVER_GAIN)
    return est, hand_wrench(model, e["q"], est)


def check_replays(res):
    """Replay success, speed, free-motion reading and the grasp offset."""
    for job in PRACTICE:
        model = model_for_job(job)
        env, demos = make_env(job), Demos(job)
        rec = Recorder(env)
        t0, steps, wins, free, lens, offsets = time.time(), 0, 0, [], [], []
        for i in range(50):
            e = replay(env, rec, demos, i)
            steps += len(e["action"])
            wins += bool(e["success"][-1])
            lens.append(int(e["demo_len"]))
            est, F = felt(model, e)
            st = contact_state(e["robot_contact_n"], e["grasp"], e["obj_contact_n"])
            touch = e["robot_contact_n"] > 0.01          # any contact at all ends the free part
            first = int(np.argmax(touch)) if touch.any() else len(st)
            if first > 20:
                free.append(np.concatenate([est[5:first] ** 2, F[5:first, :3] ** 2], axis=1).mean(axis=0))
            still = np.abs(e["q"][-1] - e["q"][-50]).max() < 1e-4
            if job == "PickCube-v1" and e["grasp"][-50:].all() and still:
                offsets.append(F[-50:, :3].mean(axis=0) - np.array([0, 0, -0.064 * G]))
        env.close()
        free = np.sqrt(np.mean(free, axis=0))
        res["replay"][job] = {
            "demos": 50, "success_rate": wins / 50, "mean_demo_steps": float(np.mean(lens)),
            "time_limit_steps": int(2 * np.mean(lens)),
            "control_steps_per_s_with_recorder": steps / (time.time() - t0),
            "free_motion_torque_rms_nm": free[:7].round(4).tolist(),
            "free_motion_hand_force_rms_n": free[7:].round(4).tolist(),
        }
        if offsets:
            off = np.array(offsets)
            res["grasp_offset_pickcube"] = {
                "episodes": len(off), "mean_n": off.mean(axis=0).round(3).tolist(),
                "sd_n": off.std(axis=0).round(3).tolist(),
                "mean_size_n": float(np.linalg.norm(off, axis=1).mean().round(3)),
                "note": "felt force minus the cube's true weight while holding still; a simulator artefact",
            }
        print(job, res["replay"][job], flush=True)


def check_determinism(res):
    env, demos = make_env("PickCube-v1"), Demos("PickCube-v1")
    rec = Recorder(env)
    worst = 0.0
    for i in range(20):
        a, b = replay(env, rec, demos, i), replay(env, rec, demos, i)
        worst = max(worst, float(np.abs(a["q"] - b["q"]).max()), float(np.abs(a["obj_pose"] - b["obj_pose"]).max()))
    env.close()
    res["determinism"] = {"replays": 20, "max_abs_difference": worst, "bit_identical": worst == 0.0}
    print("determinism", res["determinism"], flush=True)


def check_known_forces(res):
    """Push on the hand, and pull on a held cube, with known forces; compare what the robot feels."""
    model = model_for_job("PickCube-v1")
    env, demos = make_env("PickCube-v1"), Demos("PickCube-v1")
    rec = Recorder(env)
    u = env.unwrapped
    push = {"hand": None, "cube": None}

    def before():
        if push["hand"] is not None:
            hand = [l for l in u.agent.robot._objs[0].links if l.name.endswith("panda_hand")][0]
            hand.add_force_at_point(np.array(push["hand"], np.float32), np.array(u.agent.tcp._objs[0].pose.p, np.float32))
        if push["cube"] is not None:
            rigid(u.cube).add_force_at_point(np.array(push["cube"], np.float32), np.array(u.cube._objs[0].pose.p, np.float32))

    out = {}
    env.reset(seed=0, options={"reconfigure": True})
    rec.start()
    u._before_simulation_step = before
    a = np.array(u.agent.robot._objs[0].qpos[:8], dtype=np.float32)
    a[7] = 1.0
    for k in range(50):
        push["hand"] = [0, 0, -5.0] if 10 <= k < 30 else ([3.0, 0, 0] if k >= 30 else None)
        _, _, _, _, info = env.step(a)
        rec.on_control_step(a, info)
    _, F = felt(model, rec.episode())
    push["hand"] = None
    out["hand_5n_down"] = {"applied": [0, 0, -5.0], "felt": F[120:150, :3].mean(axis=0).round(4).tolist()}
    out["hand_3n_forward"] = {"applied": [3.0, 0, 0], "felt": F[220:250, :3].mean(axis=0).round(4).tolist()}

    reset_to_demo(env, demos, 0)
    rec.start()
    acts = demos.actions(0)
    for k in range(len(acts) + 100):
        a = acts[min(k, len(acts) - 1)]
        push["cube"] = [0, 0, -2.0] if k >= len(acts) + 60 else None
        _, _, _, _, info = env.step(a)
        rec.on_control_step(a, info)
    _, F = felt(model, rec.episode())
    n = len(acts) * 5
    change = F[n + 450:n + 500, :3].mean(axis=0) - F[n + 250:n + 300, :3].mean(axis=0)
    out["pull_2n_on_held_cube"] = {"applied_change": [0, 0, -2.0], "felt_change": change.round(4).tolist()}
    env.close()
    res["known_forces"] = out
    print("known forces", out, flush=True)


def check_snapshot(res):
    """Two ways to return to a mid-episode moment: restore a snapshot, or replay from the start."""
    env, demos = make_env("PickCube-v1"), Demos("PickCube-v1")
    u = env.unwrapped

    def tail(i, at, restore):
        reset_to_demo(env, demos, i)
        acts = demos.actions(i)
        for a in acts[:at]:
            env.step(a)
        if restore:
            snap = u.get_state_dict()
            for a in acts[at:at + 20]:
                env.step(a)
            u.set_state_dict(snap)
        out = []
        for a in acts[at:at + 20]:
            env.step(a)
            out.append(u.get_state()[0].numpy().copy())
        return np.array(out)

    snap_diff = max(float(np.abs(tail(i, at, False) - tail(i, at, True)).max()) for i in range(3) for at in (20, 30, 40))
    replay_diff = max(float(np.abs(tail(i, at, False) - tail(i, at, False)).max()) for i in range(3) for at in (20, 30, 40))
    env.close()
    res["snapshot"] = {
        "steps_compared": 20, "restore_snapshot_max_difference": snap_diff,
        "replay_from_start_max_difference": replay_diff,
        "exact_branching": "replay from the start" if replay_diff == 0.0 else "none",
    }
    print("snapshot", res["snapshot"], flush=True)


def pads(env):
    art = env.unwrapped.agent.robot._objs[0]
    return [sh for l in art.links if "finger" in l.name for sh in l.collision_shapes]


def grip_capacity(job, obj_index=0, demo=0, friction_scale=1.0, scale_pads=True, ramp_n_per_step=0.1):
    """Largest downward load (N) the grasp holds at rest, object weight included."""
    env, demos = make_env(job), Demos(job)
    rec = Recorder(env)
    u = env.unwrapped
    reset_to_demo(env, demos, demo)
    obj = task_objects(env)[obj_index]
    body = rigid(obj)
    if friction_scale != 1.0:
        for sh in (pads(env) if scale_pads else []) + list(body.collision_shapes):
            old = sh.physical_material
            sh.physical_material = sapien.physx.PhysxMaterial(old.static_friction * friction_scale,
                                                              old.dynamic_friction * friction_scale, old.restitution)
    pull = {"f": 0.0}
    u._before_simulation_step = lambda: body.add_force_at_point(
        np.array([0, 0, -pull["f"]], np.float32), np.array(obj._objs[0].pose.p, np.float32)) if pull["f"] else None
    rec.start()
    z0 = float(obj.pose.p[0, 2])
    acts = demos.actions(demo)
    held = None
    for a in acts:
        _, _, _, _, info = env.step(a)
        if bool(u.agent.is_grasping(obj)[0]) and float(obj.pose.p[0, 2]) > z0 + 0.03:
            held = a
            break
    if held is None:
        env.close()
        return None
    for _ in range(10):
        env.step(held)
    grip = float(np.mean(rec.rows["fingertip_force"][-1]))
    gap0 = float(u.agent.tcp.pose.p[0, 2] - obj.pose.p[0, 2])
    weight = float(body.mass) * G
    slip_at = None
    for k in range(int(60 / ramp_n_per_step)):  # slow ramp, so the reading overshoots the slip point little
        pull["f"] = ramp_n_per_step * (k + 1)
        env.step(held)
        if abs(float(u.agent.tcp.pose.p[0, 2] - obj.pose.p[0, 2]) - gap0) > 0.002:
            slip_at = pull["f"]
            break
    env.close()
    if slip_at is None:
        return {"capacity_n": None, "weight_n": weight, "grip_force_n": grip, "note": "no slip up to 60 N"}
    return {"capacity_n": slip_at + weight, "weight_n": weight, "grip_force_n": grip,
            "margin": (slip_at + weight) / weight}


def check_grip_margin(res):
    out = {}
    for job, idx in (("PickCube-v1", 0), ("StackCube-v1", 0)):
        caps = [grip_capacity(job, idx, demo=d) for d in range(5)]
        caps = [c for c in caps if c and c["capacity_n"]]
        cap = float(np.median([c["capacity_n"] for c in caps]))
        weight = caps[0]["weight_n"]
        entry = {
            "episodes": len(caps), "object_weight_n": round(weight, 3),
            "grip_force_per_finger_n": round(float(np.median([c["grip_force_n"] for c in caps])), 2),
            "capacity_n": round(cap, 2), "margin": round(cap / weight, 1),
        }
        # A1: heavy = mass factor that leaves a margin of 2, capped at 3 kg.
        mass_factor = cap / (2 * weight)
        entry["heavy_mass_factor"] = round(min(mass_factor, 3.0 * G / weight), 1)
        entry["heavy_capped_by_payload"] = bool(mass_factor > 3.0 * G / weight)
        # A1: slippery = friction scale (pads and object) that leaves a margin of 2, by bisection.
        lo, hi = 0.0, 1.0
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            c = grip_capacity(job, idx, demo=0, friction_scale=mid)
            m = (c["capacity_n"] / weight) if c and c.get("capacity_n") else 0.0
            lo, hi = (lo, mid) if m > 2.0 else (mid, hi)
        entry["slippery_friction_factor"] = round(0.5 * (lo + hi), 3)
        out[job] = entry
        print("grip margin", job, entry, flush=True)
    out["note"] = "CPU simulator, preliminary; step 0 on the GPU simulator fixes the final factors (amendment A1)"
    res["grip_margin"] = out


def main():
    res = {"simulator": "physx_cpu (laptop, preliminary)", "gpu_temp_start_c": gpu_temp(), "replay": {}}
    only = sys.argv[1:] or ["replays", "determinism", "known", "snapshot", "grip"]
    if OUT.exists():
        res.update(json.loads(OUT.read_text()))
    if "known" in only:
        check_known_forces(res)
    if "snapshot" in only:
        check_snapshot(res)
    if "determinism" in only:
        check_determinism(res)
    if "grip" in only:
        check_grip_margin(res)
    if "replays" in only:
        check_replays(res)
    res["gpu_temp_end_c"] = gpu_temp()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
