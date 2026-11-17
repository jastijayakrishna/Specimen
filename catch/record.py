"""Records one episode at the physics rate (100 Hz): robot signals and simulator truth.

CPU simulator only (laptop stage). Signals are what a real arm reports; truth is
kept in separate keys and never reaches a detector.
"""
import os

import numpy as np

from catch.sim import task_objects
from catch.world import SIM_DT

SIGNAL_KEYS = ("q", "qd", "target", "joint_torque")
TRUTH_KEYS = ("tau_ext_true", "hand_force_true", "fingertip_force", "robot_contact_n", "grasp",
              "obj_contact_n", "obj_pose")
HAND_LINKS = ("panda_hand", "panda_leftfinger", "panda_rightfinger", "panda_leftfinger_pad",
              "panda_rightfinger_pad")


def _cross(r, f):
    """Rows of r (n, 3) crossed with one vector f (3,). Much faster than np.cross for tiny inputs."""
    return np.stack([r[:, 1] * f[2] - r[:, 2] * f[1], r[:, 2] * f[0] - r[:, 0] * f[2],
                     r[:, 0] * f[1] - r[:, 1] * f[0]], axis=1)


class Recorder:
    def __init__(self, env):
        self.env = env
        self.u = env.unwrapped
        self.u._after_simulation_step = self._on_physics_step
        self.start()

    def start(self):
        """Begin a new episode. Call after env.reset: a reset may rebuild every simulator object."""
        self.art = self.u.agent.robot._objs[0]
        self.links = list(self.art.links)
        self.link_index = {l.entity.name: i for i, l in enumerate(self.links)}
        self.hand_idx = {i for i, l in enumerate(self.links) if any(l.name.endswith(h) for h in HAND_LINKS)}
        self.left_idx = {i for i, l in enumerate(self.links) if "leftfinger" in l.name}
        self.right_idx = {i for i, l in enumerate(self.links) if "rightfinger" in l.name}
        self.arm_joints = list(self.art.active_joints)[:7]
        self.objects = task_objects(self.env)
        self.obj_index = {o._objs[0].name: i for i, o in enumerate(self.objects)}
        self.base_R = self.links[0].pose.to_transformation_matrix()[:3, :3]
        self.rows = {k: [] for k in SIGNAL_KEYS + TRUTH_KEYS}
        self.ctrl = {"action": [], "success": [], "state": []}

    # ------------------------------------------------------------ 100 Hz
    def _on_physics_step(self):
        r = self.rows
        r["q"].append(np.array(self.art.qpos, dtype=np.float32))
        r["qd"].append(np.array(self.art.qvel, dtype=np.float32))
        r["target"].append(np.array([float(j.drive_target[0]) for j in self.art.active_joints], dtype=np.float32))
        # Torque each arm joint applied to its link during this step, about the joint axis:
        # the simulated counterpart of the Franka's link-side joint-torque sensors.
        r["joint_torque"].append(np.asarray(self.art.get_link_incoming_joint_forces(), dtype=np.float32)[1:8, 3])

        frames = [j.global_pose.to_transformation_matrix() for j in self.arm_joints]
        axes = np.array([T[:3, 0] for T in frames])
        origins = np.array([T[:3, 3] for T in frames])
        tcp = self.u.agent.tcp._objs[0].pose.p
        n_obj = len(self.objects)
        tau, wrench, tips = np.zeros(7), np.zeros(6), np.zeros((2, 3))
        robot_n, obj_n = 0.0, np.zeros(n_obj)
        for c in self.u.scene.px.get_contacts():
            n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
            l0, l1 = self.link_index.get(n0), self.link_index.get(n1)
            if l0 is not None and l1 is not None:
                continue                                    # the robot touching itself
            pair = np.zeros(3)
            for pt in c.points:
                f0 = np.asarray(pt.impulse, dtype=float) / SIM_DT     # force on bodies[0]
                if not f0.any():
                    continue
                pair += f0
                if l0 is None and l1 is None:
                    continue
                link, f = (l0, f0) if l0 is not None else (l1, -f0)   # force on the robot link
                pos = np.asarray(pt.position, dtype=float)
                n = min(link, 7)                                      # joints between base and this link
                if n:
                    tau[:n] += (axes[:n] * _cross(pos - origins[:n], f)).sum(axis=1)
                if link in self.hand_idx:
                    wrench[:3] += f
                    wrench[3:] += _cross((pos - tcp)[None], f)[0]
                if link in self.left_idx:
                    tips[0] += f
                if link in self.right_idx:
                    tips[1] += f
            size = float(np.linalg.norm(pair))
            if l0 is not None or l1 is not None:
                robot_n += size
            else:
                for name in (n0, n1):
                    if name in self.obj_index:
                        obj_n[self.obj_index[name]] += size
        r["tau_ext_true"].append(tau.astype(np.float32))
        r["hand_force_true"].append(np.concatenate([self.base_R.T @ wrench[:3], self.base_R.T @ wrench[3:]]).astype(np.float32))
        r["fingertip_force"].append(np.linalg.norm(tips, axis=1).astype(np.float32))
        r["robot_contact_n"].append(np.float32(robot_n))
        r["obj_contact_n"].append(obj_n.astype(np.float32))
        r["grasp"].append(np.array([bool(self.u.agent.is_grasping(o)[0]) for o in self.objects]))
        r["obj_pose"].append(np.stack([o.pose.raw_pose[0].numpy() for o in self.objects]).astype(np.float32))

    # ------------------------------------------------------------- 20 Hz
    def on_control_step(self, action, info):
        self.ctrl["action"].append(np.asarray(action, dtype=np.float32).reshape(-1))
        self.ctrl["success"].append(bool(np.asarray(info["success"]).reshape(-1)[0]))
        self.ctrl["state"].append(self.u.get_state()[0].numpy().astype(np.float32))

    def episode(self) -> dict:
        out = {k: np.stack(v) for k, v in self.rows.items()}
        out.update({k: np.stack(v) for k, v in self.ctrl.items()})
        return out


def save_run(path, e):
    """Write a run whole or not at all. The temporary's name matches no pattern that runs are read by, and it carries the
    process number, so recorders running side by side never share one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{os.getpid()}.tmp.{path.name}")
    np.savez_compressed(tmp, **e)
    tmp.replace(path)
