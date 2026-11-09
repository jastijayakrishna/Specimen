"""Rigid-body model of the Panda arm, in NumPy.

The robot's own model of its body: what the momentum observer uses to predict
how the arm should move under its motor torques. Gravity is off, matching
ManiSkill (spec section 2). The two finger joints are treated as frozen at
their measured positions (amendment A3).

Everything is expressed in the robot's base frame and batched over time:
q is (T, 9), arm velocities and accelerations are (T, 7).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).with_name("models")
JOB_ROBOTS = MODEL_DIR / "job_robots.json"
N_ARM = 7


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = 1.0
    R[..., 1, 1], R[..., 1, 2] = c, -s
    R[..., 2, 1], R[..., 2, 2] = s, c
    return R


def _mv(R, v):
    return np.einsum("...ij,...j->...i", R, v)


class ArmModel:
    def __init__(self, d: dict):
        self.names = list(d["names"])
        self.parent = np.array(d["parent"], dtype=int)
        self.jtype = list(d["jtype"])                 # "revolute" | "prismatic" | "fixed"
        self.qidx = np.array(d["qidx"], dtype=int)    # column of q, or -1
        self.p_pj = np.array(d["p_pj"], dtype=float)  # joint frame in the parent link
        self.R_pj = np.array(d["R_pj"], dtype=float)
        self.p_cj = np.array(d["p_cj"], dtype=float)  # joint frame in the child link
        self.R_cj = np.array(d["R_cj"], dtype=float)
        self.mass = np.array(d["mass"], dtype=float)
        self.com = np.array(d["com"], dtype=float)          # centre of mass, link frame
        self.inertia = np.array(d["inertia"], dtype=float)  # about the centre of mass, link frame
        tcps = [i for i, n in enumerate(self.names) if n.endswith("tcp")]
        self.tcp = tcps[0] if tcps else len(self.names) - 1          # the hand point forces are referred to

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {
            "names": self.names, "parent": self.parent.tolist(), "jtype": self.jtype,
            "qidx": self.qidx.tolist(), "p_pj": self.p_pj.tolist(), "R_pj": self.R_pj.tolist(),
            "p_cj": self.p_cj.tolist(), "R_cj": self.R_cj.tolist(), "mass": self.mass.tolist(),
            "com": self.com.tolist(), "inertia": self.inertia.tolist(),
        }

    def save(self, robot: str):
        MODEL_DIR.mkdir(exist_ok=True)
        (MODEL_DIR / f"{robot}.json").write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, robot: str = "panda") -> "ArmModel":
        """The saved model of one robot type, e.g. "panda" or "panda_wristcam"."""
        return cls(json.loads((MODEL_DIR / f"{robot}.json").read_text(encoding="utf-8")))

    @classmethod
    def from_sim(cls, env) -> "ArmModel":
        """Read link masses, inertias and joint frames from a ManiSkill CPU env."""
        art = env.unwrapped.agent.robot._objs[0]
        links = list(art.links)
        index = {l.name: i for i, l in enumerate(links)}
        uid = env.unwrapped.agent.uid                                   # link names are "scene-0-<uid>_<link>"
        active = [j.name for j in art.active_joints]
        d = {k: [] for k in ("names", "parent", "jtype", "qidx", "p_pj", "R_pj", "p_cj",
                             "R_cj", "mass", "com", "inertia")}
        for link in links:
            j = link.joint
            is_root = link.parent is None
            jt = "fixed" if is_root else ("revolute" if "revolute" in j.type else j.type)
            d["names"].append(link.name.split(uid + "_", 1)[1])
            d["parent"].append(-1 if is_root else index[link.parent.name])
            d["jtype"].append(jt)
            d["qidx"].append(active.index(j.name) if j.name in active else -1)
            for key_p, key_R, pose in (("p_pj", "R_pj", j.pose_in_parent), ("p_cj", "R_cj", j.pose_in_child)):
                T = np.eye(4) if is_root else pose.to_transformation_matrix()
                d[key_p].append(T[:3, 3].tolist())
                d[key_R].append(T[:3, :3].tolist())
            Tc = link.cmass_local_pose.to_transformation_matrix()
            Rc = Tc[:3, :3]
            d["mass"].append(float(link.mass))
            d["com"].append(Tc[:3, 3].tolist())
            d["inertia"].append((Rc @ np.diag(np.asarray(link.inertia, dtype=float)) @ Rc.T).tolist())
        return cls(d)

    def perturbed(self, rng, k: float) -> "ArmModel":
        """A wrong model: each link's mass and inertia scaled by 1 +/- 0.1*k, capped at 50%."""
        d = self.to_dict()
        scale = 1.0 + np.clip(rng.uniform(-0.1 * k, 0.1 * k, size=len(self.mass)), -0.5, 0.5)
        d["mass"] = (self.mass * scale).tolist()
        d["inertia"] = (self.inertia * scale[:, None, None]).tolist()
        return ArmModel(d)

    # ---------------------------------------------------------- kinematics
    def fk(self, q) -> dict:
        """Link poses and joint frames in the base frame. q is (T, 9)."""
        q = np.asarray(q, dtype=float)
        T = q.shape[0]
        n = len(self.names)
        rot, pos, axis, origin = [None] * n, [None] * n, [None] * n, [None] * n
        for i in range(n):
            p = self.parent[i]
            if p < 0:
                rot[i] = np.tile(np.eye(3), (T, 1, 1))
                pos[i] = np.zeros((T, 3))
                axis[i] = np.tile(np.array([1.0, 0, 0]), (T, 1))
                origin[i] = np.zeros((T, 3))
                continue
            R_j = rot[p] @ self.R_pj[i]                      # joint frame, base coords
            o = pos[p] + _mv(rot[p], self.p_pj[i])
            a = R_j[:, :, 0]
            if self.jtype[i] == "revolute":
                R_j = R_j @ _rot_x(q[:, self.qidx[i]])
                o_child = o
            elif self.jtype[i] == "prismatic":
                o_child = o + a * q[:, self.qidx[i]][:, None]
            else:
                o_child = o
            rot[i] = R_j @ self.R_cj[i].T
            pos[i] = o_child - _mv(rot[i], self.p_cj[i])
            axis[i], origin[i] = a, o
        return {"rot": rot, "pos": pos, "axis": axis, "origin": origin, "tcp_pos": pos[self.tcp],
                "tcp_rot": rot[self.tcp]}

    def jacobian(self, q):
        """(T, 6, 7): hand-point velocity (rows 0-2) and angular velocity (rows 3-5) per joint rate."""
        fk = self.fk(q)
        J = np.zeros((np.asarray(q).shape[0], 6, N_ARM))
        for i in self._arm_links():
            j = self.qidx[i]
            J[:, :3, j] = np.cross(fk["axis"][i], fk["tcp_pos"] - fk["origin"][i])
            J[:, 3:, j] = fk["axis"][i]
        return J

    def _arm_links(self):
        return [i for i in range(len(self.names)) if self.jtype[i] == "revolute" and 0 <= self.qidx[i] < N_ARM]

    # ------------------------------------------------------------ dynamics
    def rnea(self, q, qd, qdd):
        """Joint torques (T, 7) that produce accelerations qdd at state (q, qd). No gravity."""
        q, qd, qdd = (np.asarray(x, dtype=float) for x in (q, qd, qdd))
        fk = self.fk(q)
        T, n = q.shape[0], len(self.names)
        zero = np.zeros((T, 3))
        w, al, acc = [zero] * n, [zero] * n, [zero] * n      # angular vel, angular acc, origin acc
        F, N, c = [zero] * n, [zero] * n, [zero] * n
        for i in range(n):
            p = self.parent[i]
            if p >= 0:
                a, o = fk["axis"][i], fk["origin"][i]
                if self.jtype[i] == "revolute" and self.qidx[i] < N_ARM:
                    v, vd = qd[:, self.qidx[i]][:, None], qdd[:, self.qidx[i]][:, None]
                    w[i] = w[p] + a * v
                    al[i] = al[p] + a * vd + np.cross(w[p], a * v)
                else:
                    w[i], al[i] = w[p], al[p]
                r_po = o - fk["pos"][p]
                a_o = acc[p] + np.cross(al[p], r_po) + np.cross(w[p], np.cross(w[p], r_po))
                r_oc = fk["pos"][i] - o
                acc[i] = a_o + np.cross(al[i], r_oc) + np.cross(w[i], np.cross(w[i], r_oc))
            r_c = _mv(fk["rot"][i], self.com[i])
            c[i] = fk["pos"][i] + r_c
            a_c = acc[i] + np.cross(al[i], r_c) + np.cross(w[i], np.cross(w[i], r_c))
            I_w = fk["rot"][i] @ self.inertia[i] @ fk["rot"][i].transpose(0, 2, 1)
            F[i] = self.mass[i] * a_c
            N[i] = _mv(I_w, al[i]) + np.cross(w[i], _mv(I_w, w[i]))
        f = [x.copy() for x in F]
        m = [N[i] + np.cross(c[i] - fk["origin"][i], F[i]) for i in range(n)]   # about own joint origin
        tau = np.zeros((T, N_ARM))
        for i in range(n - 1, 0, -1):
            p = self.parent[i]
            if self.jtype[i] == "revolute" and self.qidx[i] < N_ARM:
                tau[:, self.qidx[i]] = np.sum(fk["axis"][i] * m[i], axis=1)
            f[p] = f[p] + f[i]
            m[p] = m[p] + m[i] + np.cross(fk["origin"][i] - fk["origin"][p], f[i])
        return tau

    def mass_times(self, q, v):
        """M(q) @ v, shape (T, 7)."""
        v = np.asarray(v, dtype=float)
        return self.rnea(q, np.zeros_like(v), v)

    def mass_matrix(self, q):
        """M(q), shape (T, 7, 7)."""
        T = np.asarray(q).shape[0]
        return np.stack([self.mass_times(q, np.tile(np.eye(N_ARM)[j], (T, 1))) for j in range(N_ARM)], axis=2)


def model_for_job(job: str) -> ArmModel:
    """The model of the robot a job uses. Jobs differ: StackCube's Panda carries a wrist camera."""
    robots = json.loads(JOB_ROBOTS.read_text(encoding="utf-8"))
    return ArmModel.load(robots[job])
