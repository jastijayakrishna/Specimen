"""Published humanoid controllers, frozen, on one common body per robot. Each is a function from what the robot senses to joint targets, 50 times a
second; the motors turn targets into torque with the gains that its authors ship. Inputs follow each project's own deployment code."""
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

DATA = Path(__file__).parents[1] / "data"
HOLO, DEEP = DATA / "src-holosoma/src", DATA / "src-mujoco_playground/rss2025/mujoco_playground/experimental/sim2sim/onnx"
BODY = {"g1": HOLO / "holosoma/holosoma/data/robots/g1/g1_29dof.xml", "t1": HOLO / "holosoma/holosoma/data/robots/t1/t1_29dof.xml"}
LEGS = {"g1": np.arange(12), "t1": np.arange(17, 29)}
FEET = {"g1": ("left_ankle_roll_link", "right_ankle_roll_link"), "t1": ("left_foot_link", "right_foot_link")}
TRUNK = {"g1": "torso_link", "t1": "Trunk"}
DT, SUB = 0.002, 10
BENT = [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0]
T1 = [0, 0, 0.2, -1.35, 0, -0.5, 0, 0, 0, 0.2, 1.35, 0, 0.5, 0, 0, 0, 0] + [-0.2, 0, 0, 0.4, -0.25, 0] * 2


def limits(m: Any) -> Any:
    """Each motor's largest torque. A file may limit the motor, the joint or both: the smaller holds."""
    motor, joint = m.actuator_ctrlrange[:, 1], m.jnt_actfrcrange[1:, 1]
    return np.where(m.jnt_actfrclimited[1:].astype(bool), np.minimum(motor, joint), motor)


@cache
def made(robot: str) -> Any:
    """The robot on a flat floor, its joint friction hard as in a real gearbox (MuJoCo's own creeps)."""
    s = mujoco.MjSpec.from_file(str(BODY[robot]))  # type: ignore[attr-defined]
    s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], friction=[1.0, 0.005, 0.0001], contype=1, conaffinity=1, condim=3)  # type: ignore[attr-defined]
    m = s.compile()
    m.opt.timestep = DT
    m.jnt_actfrcrange[1:] = np.outer(limits(m), [-1, 1])
    m.dof_solref[6:], m.dof_solimp[6:] = (0.004, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)
    return m


def model(robot: str) -> Any:
    """A robot of its own, to be changed at will."""
    return deepcopy(made(robot))


@cache
def network(file: Path) -> Any:
    import onnxruntime as ort  # type: ignore
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    return ort.InferenceSession(str(file), o, providers=["CPUExecutionProvider"])


class Sense:
    """The robot's state as its controller wants it."""

    def __init__(self, d):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, d.qpos[3:7])  # type: ignore[attr-defined]
        self.down, self.gyro, self.q, self.v = -r.reshape(3, 3)[2], d.qvel[3:6].copy(), d.qpos[7:].copy(), d.qvel[6:].copy()
        self.velocity = r.reshape(3, 3).T @ d.qvel[:3]


class Brain:
    robot, still, period, scale = "g1", BENT, 1.0, 0.25
    file: Any
    kp: Any
    kd: Any

    def __init__(self):
        self.net = network(self.file)
        self.still, self.input = np.array(self.still, float), self.net.get_inputs()[0].name
        self.setup()
        self.kp, self.kd = np.array(self.kp, float), np.array(self.kd, float)
        size = self.net.get_outputs()[0].shape[-1]
        self.last, self.phase = np.zeros(size if isinstance(size, int) else 12), np.array([0.0, np.pi])

    def setup(self) -> None:
        """What the project's own files say: gains, resting pose."""

    def see(self, s: Any, c: Any) -> Any:
        raise NotImplementedError

    def __call__(self, s, command):
        x = np.concatenate([np.ravel(p) for p in self.see(s, np.array(command, float))]).astype(np.float32)
        self.last = self.net.run(None, {self.input: x[None]})[0][0].astype(float)
        self.phase = np.fmod(self.phase + 2 * np.pi * 0.02 / self.period + np.pi, 2 * np.pi) - np.pi
        return self.act()

    def act(self):
        return self.still + self.scale * self.last


class Amazon(Brain):
    """Holosoma: terms in alphabetical order."""
    turn, speed = 0.25, 0.05

    def setup(self):
        meta = self.net.get_modelmeta().custom_metadata_map
        self.kp, self.kd = yaml.safe_load(meta["kp"]), yaml.safe_load(meta["kd"])

    def see(self, s, c):
        return self.last, s.gyro * self.turn, c[2], c[:2], np.cos(self.phase), s.q - self.still, s.v * self.speed, s.down, np.sin(self.phase)


class AmazonPPO(Amazon):
    file = HOLO / "holosoma_inference/holosoma_inference/models/loco/g1_29dof/ppo_g1_29dof.onnx"


class AmazonSAC(Amazon):
    file = HOLO / "holosoma_inference/holosoma_inference/models/loco/g1_29dof/fastsac_g1_29dof.onnx"


class BoosterPPO(Amazon):
    robot, still, turn, speed = "t1", T1, 1.0, 0.1
    file = HOLO / "holosoma_inference/holosoma_inference/models/loco/t1_29dof/ppo_t1_29dof.onnx"


class BoosterSAC(BoosterPPO):
    file = HOLO / "holosoma_inference/holosoma_inference/models/loco/t1_29dof/fastsac_t1_29dof.onnx"


class Unitree(Brain):
    """unitree_rl_lab: its own joint order; five steps of every term, oldest first."""
    file = DATA / "src-unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx"

    def setup(self):
        c = yaml.safe_load((self.file.parents[1] / "params/deploy.yaml").read_text())
        self.order, self.kp, self.kd, self.past = np.array(c["joint_ids_map"]), c["stiffness"], c["damping"], None
        self.still[self.order] = c["default_joint_pos"]

    def see(self, s, c):
        now = [s.gyro * 0.2, s.down, c, (s.q - self.still)[self.order], s.v[self.order] * 0.05, self.last]
        self.past = [now] * 5 if self.past is None else [*self.past[1:], now]
        return [np.concatenate([p[i] for p in self.past]) for i in range(len(now))]

    def act(self):
        out = self.still.copy()
        out[self.order] += 0.25 * self.last
        return out


class DeepMind(Brain):
    """MuJoCo Playground, RSS 2025: reads its true velocity."""
    file, scale, period = DEEP / "g1_policy.onnx", 0.5, 1 / 1.5
    kp, kd = [75, 75, 75, 75, 20, 2] * 2 + [75] * 3 + [75, 75, 75, 75, 2, 2, 2] * 2, [2, 2, 2, 2, 1, 0.2] * 2 + [2] * 3 + [2, 2, 2, 2, 0.2, 0.2, 0.2] * 2

    def setup(self):
        self.still[14] = 0.073

    def see(self, s, c):
        at = s.velocity + np.cross(s.gyro, [0.04525, 0, -0.08339])
        return at, s.gyro, s.down, c, s.q - self.still, s.v, self.last, np.cos(self.phase), np.sin(self.phase)


class Falcon(Brain):
    """FALCON's decoupled walker: moves legs and waist, holds the arms; terms in alphabetical order."""
    file, period, still = DATA / "src-FALCON/sim2real/models/dec_loco/g1_29dof.onnx", 0.9, [-0.1, 0, 0, 0.3, -0.2, 0] * 2 + [0] * 17

    def setup(self):
        c = yaml.safe_load((DATA / "src-FALCON/sim2real/config/g1/g1_29dof.yaml").read_text())
        self.kp, self.kd = c["JOINT_KP"], c["JOINT_KD"]

    def see(self, s, c):
        t = self.phase[0]
        return self.last, s.gyro * 0.25, c[2], c[:2], 1.0, np.zeros(3), np.cos(t), s.q - self.still, s.v * 0.05, s.down, np.zeros(14), np.sin(t)

    def act(self):
        return self.still + 0.25 * np.r_[self.last, np.zeros(14)]


class OpenTrack(Brain):
    """OpenTrack's walker: moves the legs only, sees all joints but the wrists' pitch and yaw."""
    file, period = DATA / "src-OpenTrack/deploy/storage/policy/G1-Walk.onnx", 1 / 1.2
    seen = np.r_[0:12, 12:19, 22:26]

    def setup(self):
        c = yaml.safe_load((DATA / "src-OpenTrack/deploy/storage/g1_tracking_constant.yaml").read_text())
        self.still, self.kp, self.kd = np.array(c["DEFAULT_QPOS"], float), np.ravel(c["KPs"]), np.ravel(c["KDs"])

    def see(self, s, c):
        return s.gyro, s.down, (s.q - self.still)[self.seen], s.v[self.seen], self.last, 1.0, c, 0.05, np.cos(self.phase), np.sin(self.phase)

    def act(self):
        return self.still + 0.5 * np.r_[self.last, np.zeros(17)]


BRAINS = {b.__name__: b for b in (AmazonPPO, AmazonSAC, Unitree, DeepMind, Falcon, OpenTrack, BoosterPPO, BoosterSAC)}


def walk(brain, m, seconds, command, hook=None, step=None):
    """Whether it fell, and how far it went (m). hook(data, asked) returns the torque each motor really gives; step(m, data) is the physics, MuJoCo's if not given."""
    step = step or mujoco.mj_step  # type: ignore[attr-defined]
    d = mujoco.MjData(m)  # type: ignore[attr-defined]
    d.qpos[7:], d.qpos[2] = brain.still, 0.0
    mujoco.mj_forward(m, d)  # type: ignore[attr-defined]
    low = min(mujoco.mj_geomDistance(m, d, g, m.geom("floor").id, 5.0, None) for g in range(m.ngeom) if m.geom_bodyid[g] and (m.geom_contype[g] or m.geom_conaffinity[g]))  # type: ignore[attr-defined]
    d.qpos[2] = height = 0.002 - low
    limit, target = m.jnt_actfrcrange[1:], brain.still
    for t in range(int(seconds / DT)):
        if t % SUB == 0:
            target = brain(Sense(d), command)
        asked = np.clip(brain.kp * (target - d.qpos[7:]) - brain.kd * d.qvel[6:], limit[:, 0], limit[:, 1])
        d.ctrl[:] = asked if hook is None else hook(d, asked)
        step(m, d)
        if d.qpos[2] < 0.6 * height or 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2) < 0.3:
            return t * DT, d.qpos[:2].copy()
    return None, d.qpos[:2].copy()


if __name__ == "__main__":
    import sys
    b = BRAINS[sys.argv[1]]()
    m = model(b.robot)
    print(sys.argv[1], *[f"| {c}: fell {f}, at {p.round(1)}" for c in ((0.5, 0, 0), (0, 0, 0)) for f, p in [walk(BRAINS[sys.argv[1]](), m, 10.0, c)]])
