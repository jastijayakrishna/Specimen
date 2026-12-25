"""A humanoid for Specimen: Unitree's pre-trained G1 or H1 walking policy in MuJoCo, without a viewer, with a push and a fall rule.

The loop is that of deploy/deploy_mujoco/deploy_mujoco.py in github.com/unitreerobotics/unitree_rl_gym (read, not run),
with the numbers of its configs/g1.yaml or h1.yaml: 500 Hz physics, PD torques at every physics step, a new action at 50 Hz.
The clone is expected in data/humanoid/unitree_rl_gym. CPU only.
"""

import hashlib
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import yaml

from robot.paths import GYM

SIM_DT = 0.002
DECIMATION = 10
CTRL_HZ = round(1 / (SIM_DT * DECIMATION))
PERIOD = 0.8                    # s, the gait clock of the deploy script
CONTACT_N = 1.0                 # a foot is down from this force, as in the reward that trained the policy
# Sensor noise the policy was trained with (legged_gym's legged_robot_config.py, which the G1 config keeps): uniform within
# these of the truth for joint angle (rad), joint speed (rad/s), gyro (rad/s) and the gravity direction.
NOISE = (0.01, 1.5, 0.2, 0.05)
# Fallen: pelvis below 0.5 m (it walks at 0.75 to 0.78 m) or tilted more than 0.8 rad (it walks within 0.11 rad; the roll at which its training ended an episode).
FALL_HEIGHT, FALL_TILT = 0.5, 0.8
H1_FALL_HEIGHT = 0.67           # the H1 walks at 1.03 m: the same 65% of it
SECONDS = 10                    # per run
PUSH_S = (2, 6)                 # a push comes at a seeded time in this span
FORCE_ROWS = CTRL_HZ // 5       # and lasts 0.2 s
# Commands (forward m/s, sideways m/s, turn rad/s) are drawn between these; every corner walked 10 s, and training drew from -1 to 1 for each.
CMD_LOW, CMD_HIGH = (0, -0.3, -0.5), (1, 0.3, 0.5)


# SHA-256 of every file of Unitree's repository that a simulation depends on, line endings made \n in the text ones.
PINNED = {
    "deploy/deploy_mujoco/configs/g1.yaml": "73044e7d355c61915695c16d6e09eb3efef46eec1e3d708fd3eb9157dfe3bbbb",
    "deploy/pre_train/g1/motion.pt": "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d",
    "resources/robots/g1_description/scene.xml": "482d49902ca2b9fdc49d84ef5d8779fa69d66bc53ef440b4bf50079d1bac9995",
    "resources/robots/g1_description/g1_12dof.xml": "747ede40aa726b7352bae8353e95d0d0f908cec2257a27cbd78bc6e5a2d5a314",
    "deploy/deploy_mujoco/configs/h1.yaml": "4e509fa63fda52e38d21d9f1924b7c0d6bf9dfd1c2d9b94450b7f6e7ca281329",
    "deploy/pre_train/h1/motion.pt": "44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb",
    "resources/robots/h1/scene.xml": "88ffcccad2c5df71a7472b4b30ec7e4ea06e045efc6b4e11ccd8bebc2848f0b3",
    "resources/robots/h1/h1.xml": "2bee8abddbf4bc093bcdb2266c7139cd1c78e279bf65f7ee9fde41fe599900d4",
}


class NoWalkers(FileNotFoundError):
    """Unitree's files have not been downloaded."""


def verify(folder: Path = GYM) -> None:
    """Refuse to simulate on missing files, or on any but the pinned ones: another policy or body would change every number without an error."""
    for name, digest in PINNED.items():
        path = folder / name
        if not path.is_file():
            raise NoWalkers(f"{path} is missing: download Unitree's walkers with the two git commands in README.md")
        data = path.read_bytes()
        if hashlib.sha256(data if path.suffix == ".pt" else data.replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"{path} is not the version this study used: check out the commit given in README.md")


@lru_cache(maxsize=4)
def _load_config(robot: str) -> dict[str, Any]:
    verify()
    return yaml.safe_load((GYM / f"deploy/deploy_mujoco/configs/{robot}.yaml").read_text(encoding="utf-8"))


def config(robot: str = "g1") -> dict[str, Any]:
    """Load the Unitree MuJoCo deployment YAML config for `robot` lazily."""
    return dict(_load_config(robot))


def observation(
    qpos: np.ndarray,
    qvel: np.ndarray,
    cmd: np.ndarray,
    action: np.ndarray,
    t: float,
    default: np.ndarray,
) -> np.ndarray:
    """The 47 numbers the policy reads (41 for the H1's ten joints), laid out and scaled as in the deploy script. t: simulated seconds so far.
    The scales are the G1's, which the H1's config repeats (a test checks this)."""
    cfg = _load_config("g1")
    cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)
    qw, qx, qy, qz = qpos[3:7]
    gravity = [2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)]
    phase = t % PERIOD / PERIOD
    return np.concatenate([
        qvel[3:6] * cfg["ang_vel_scale"],
        gravity,
        cmd * cmd_scale,
        (qpos[7:] - default) * cfg["dof_pos_scale"],
        qvel[6:] * cfg["dof_vel_scale"],
        action,
        [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)],
    ]).astype(np.float32)


def fallen(height: np.ndarray | float, tilt: np.ndarray | float, fall_height: float = FALL_HEIGHT) -> Any:
    """Return boolean mask/scalar indicating whether height or tilt exceeds fall bounds; a non-finite state counts as a fall, never as standing."""
    return (height < fall_height) | (tilt > FALL_TILT) | ~np.isfinite(height) | ~np.isfinite(tilt)


class Walker:
    """Headless MuJoCo humanoid runner wrapping Unitree's frozen TorchScript policy."""

    def __init__(self, robot: str = "g1", noise: float = 0.0) -> None:
        """robot: "g1" or "h1". noise: how much of NOISE is in every reading, of the policy and of whoever watches the log; 0 is perfect sensors."""
        torch.set_num_threads(1)
        cfg, self.noise = config(robot), noise
        self.action_scale = float(cfg["action_scale"])
        self.kp, self.kd, self.default = (np.array(cfg[k], dtype=np.float32) for k in ("kps", "kds", "default_angles"))
        self.fall_height = FALL_HEIGHT if robot == "g1" else H1_FALL_HEIGHT
        self.model = mujoco.MjModel.from_xml_path(cfg["xml_path"].format(LEGGED_GYM_ROOT_DIR=GYM))  # type: ignore[attr-defined]
        self.legs = len(self.default)
        self.model.opt.timestep = SIM_DT
        self.data, self.scratch = mujoco.MjData(self.model), mujoco.MjData(self.model)  # type: ignore[attr-defined]
        self.push_mass = float(self.model.body_subtreemass[0])         # the maker's robot's kg, so every unit is pushed as hard
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, message=r".*torch\.jit\.load.*")
            self.policy = torch.jit.load(cfg["policy_path"].format(LEGGED_GYM_ROOT_DIR=GYM), map_location="cpu")
        self.floor = self.model.geom("floor").id
        self.feet = self.model.jnt_bodyid[[self.legs // 2, self.legs]].tolist()        # the body each leg's last joint moves, left then right
        self.model.geom_priority[self.floor] = 1            # the floor's friction decides, not the larger of floor and foot
        self.friction, self.torque_limit = self.model.geom_friction[self.floor, 0], self.model.jnt_actfrcrange.copy()
        self.advance: Any = mujoco.mj_step  # type: ignore[attr-defined]  # one physics step: MuJoCo's, or another engine's
        self.play: dict[int, float] = {}                                # worn gears: joint and free play (rad); PhysX only
        self.observer: Any = None                                       # called with the walker before every physics step, if set
        self.contact_estimate: tuple[tuple[int, ...], np.ndarray] | None = None        # None: the simulator's contact force. Else (actuated-joint indices, |torque| thresholds) for the two feet.

    def estimate_contact(self, indices: Any, thresholds: Any) -> None:
        """Take a foot as down when the named joint's torque exceeds a threshold fit on quiet walking. Without it the simulator's force is used."""
        self.contact_estimate = (tuple(indices), np.asarray(thresholds, float))

    def reset(self, cmd: np.ndarray) -> None:
        """Reset simulation, policy memory, reflex, and RNG state for a new command."""
        mujoco.mj_resetData(self.model, self.data)  # type: ignore[attr-defined]
        self.model.jnt_actfrcrange[:] = self.torque_limit
        self.policy.hidden_state.zero_()
        self.policy.cell_state.zero_()
        self.cmd, self.action, self.target, self.clock = cmd, np.zeros(self.legs, dtype=np.float32), self.default, 0
        self.tempo, self.stiffness, self.felt_v = DECIMATION, 1.0, np.zeros(3)
        self.rng = np.random.default_rng(0)

    def step(self, *, observe: bool = True) -> dict[str, Any]:
        """One control step: ten physics steps of PD torque toward the last joint targets, then a new action. Returns the row to log.

        Besides the command, two things can be set from outside: tempo, how far the gait clock moves per control step (in physics
        steps; 10 is the trained 0.8 s cycle), and stiffness, a factor on the PD torques."""
        d = self.data
        # MuJoCo updates these array views in place at every physics step.
        n = self.legs
        joint_pos, joint_vel, ctrl = d.qpos[7 : 7 + n], d.qvel[6 : 6 + n], d.ctrl[:n]
        for _ in range(DECIMATION):
            ctrl[:] = ((self.target - joint_pos) * self.kp - joint_vel * self.kd) * self.stiffness
            if self.observer is not None:
                self.observer(self)
            self.advance(self.model, d)
        self.clock += self.tempo
        qpos, qvel = d.qpos[: 7 + n].copy(), d.qvel[: 6 + n].copy()
        if self.noise:
            qpos[7:] += self.noise * NOISE[0] * self.rng.uniform(-1, 1, n)
            qvel[6:] += self.noise * NOISE[1] * self.rng.uniform(-1, 1, n)
            qvel[3:6] += self.noise * NOISE[2] * self.rng.uniform(-1, 1, 3)
        obs = observation(qpos, qvel, self.cmd, self.action, self.clock * SIM_DT, self.default)
        tilt = np.arccos(np.clip(-obs[5], -1, 1))                                   # the truth, for the fall rule: read before the gravity reading gets its noise
        if self.noise:
            obs[3:6] += np.float32(self.noise * NOISE[3]) * self.rng.uniform(-1, 1, 3).astype(np.float32)
        self.obs = obs                                              # what the policy read, noise included
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(obs)[None]).numpy()[0]
        self.target = self.action * self.action_scale + self.default
        if not observe:
            return {"height": d.qpos[2], "tilt": tilt}
        row = {"phase": self.clock * SIM_DT % PERIOD / PERIOD, "foot_force": self.foot_forces(), "q": qpos[7:], "qd": qvel[6:],
               "torque": d.qfrc_actuator[6 : 6 + n].copy(), "gyro": qvel[3:6], "gravity": obs[3:6], "height": d.qpos[2], "tilt": tilt}
        felt = self.felt_velocity(row["q"], row["qd"], row["gyro"], row["foot_force"])
        self.felt_v = self.felt_v if felt is None else felt         # in the air: the last velocity felt
        return row | {"felt_v": self.felt_v}

    def foot_forces(self) -> np.ndarray:
        """Normal force (N) of the floor on each foot, left then right.

        With a contact estimate, the number is the joint torque that stood in for the force, or 0 when the foot counts as up.
        felt_velocity only uses these as weights."""
        if self.contact_estimate is not None:
            indices, thresholds = self.contact_estimate
            torque = np.abs(self.data.qfrc_actuator[6:][list(indices)])
            return np.where(torque >= thresholds, torque, 0.0)
        force, wrench = np.zeros(2), np.zeros(6)
        for i, c in enumerate(self.data.contact):
            bodies = self.model.geom_bodyid[c.geom]
            if bodies.min() == 0 and bodies.max() in self.feet:         # the floor is the only geom of body 0, the world
                mujoco.mj_contactForce(self.model, self.data, i, wrench)  # type: ignore[attr-defined]
                force[self.feet.index(bodies.max())] += wrench[0]
        return force

    def felt_velocity(self, q: np.ndarray, qd: np.ndarray, gyro: np.ndarray, foot_force: np.ndarray) -> np.ndarray | None:
        """The pelvis velocity in its own frame as the legs feel it, from one logged row; None with no foot down.

        A foot that presses on the floor is taken to stand still, so the pelvis moves against that foot's velocity relative to it.
        That follows from the joint angles, the joint speeds and the gyro alone. Feet are weighted by their force."""
        if foot_force.max() < CONTACT_N:
            return None
        s, v, jac = self.scratch, np.zeros(3), np.zeros((3, self.model.nv))
        s.qpos[7 : 7 + self.legs], s.qvel[3:6], s.qvel[6 : 6 + self.legs] = q, gyro, qd             # the scratch pelvis is upright and still: its frame is the world's
        mujoco.mj_kinematics(self.model, s)  # type: ignore[attr-defined]
        mujoco.mj_comPos(self.model, s)  # type: ignore[attr-defined]
        for foot, f in zip(self.feet, foot_force, strict=True):
            mujoco.mj_jacBody(self.model, s, jac, None, foot)  # type: ignore[attr-defined]
            v -= f * (jac[:, 3:] @ s.qvel[3:])
        return v / foot_force.sum()


class Episode:
    """A run from a seed, one control step at a time. The seed fixes the command, and when and in which direction the push comes.

    strength: the push is a horizontal force on the pelvis for FORCE_ROWS, worth this many m/s of impulse per kg of the maker's robot, so the
    same force whatever this unit weighs. None: a quiet walk."""

    def __init__(self, walker: Walker, seed: int, strength: float | None = None) -> None:
        rng = np.random.default_rng(seed)
        walker.reset(rng.uniform(CMD_LOW, CMD_HIGH).astype(np.float32))
        walker.rng = np.random.default_rng([seed, 1])               # the run's sensor noise: its own stream, so the seed's other draws stay as they were
        walker.model.geom_friction[walker.floor, 0] = walker.friction
        self.walker, self.row = walker, 0
        self.at, self.angle = int(rng.uniform(*PUSH_S) * CTRL_HZ), rng.uniform(0, 2 * np.pi)
        self.force = walker.push_mass * (strength or 0.0) * CTRL_HZ / FORCE_ROWS * np.array([np.cos(self.angle), np.sin(self.angle)])

    def step(self, *, observe: bool = True) -> dict[str, Any]:
        """Advance one control step, pushed or not."""
        push = self.walker.data.xfrc_applied[1, :2]
        push[:] = self.force if 0 <= self.row - self.at < FORCE_ROWS else 0
        self.row += 1
        try:
            return self.walker.step(observe=observe)
        finally:
            push[:] = 0
