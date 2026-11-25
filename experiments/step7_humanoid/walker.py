"""A humanoid for Catch: Unitree's pre-trained G1 or H1 walking policy in MuJoCo, without a viewer, with mishaps and a fall rule.

The loop is that of deploy/deploy_mujoco/deploy_mujoco.py in github.com/unitreerobotics/unitree_rl_gym (read, not run),
with the numbers of its configs/g1.yaml or h1.yaml: 500 Hz physics, PD torques at every physics step, a new action at 50 Hz.
The clone is expected in data/humanoid/unitree_rl_gym. CPU only. Run by experiments/step7_humanoid/run.py.
"""
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

GYM = Path("data/humanoid/unitree_rl_gym")


def config(robot) -> dict:
    return yaml.safe_load((GYM / f"deploy/deploy_mujoco/configs/{robot}.yaml").read_text())


CFG = config("g1")              # the H1's has the same timing and scales; a walker reads its own gains and default angles
DEFAULT, CMD_SCALE = (np.array(CFG[k], dtype=np.float32) for k in ("default_angles", "cmd_scale"))
SIM_DT, DECIMATION = CFG["simulation_dt"], CFG["control_decimation"]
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
MISHAP_S = (2, 6)               # a mishap strikes at a seeded time in this span
SLIP_S = 2                      # how long the floor stays slippery
# Commands (forward m/s, sideways m/s, turn rad/s) are drawn between these; every corner walked 10 s, and training drew from -1 to 1 for each.
CMD_LOW, CMD_HIGH = (0, -0.3, -0.5), (1, 0.3, 0.5)
PHYSICS = mujoco.mjtState.mjSTATE_INTEGRATION
CROUCH = np.tile(np.float32([-0.2, 0, 0, 0.4, -0.2, 0]), 2)        # rad, per leg: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll


def observation(qpos, qvel, cmd, action, t, default=DEFAULT):
    """The 47 numbers the policy reads (41 for the H1's ten joints), laid out and scaled as in the deploy script. t: simulated seconds so far."""
    qw, qx, qy, qz = qpos[3:7]
    gravity = [2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)]
    phase = t % PERIOD / PERIOD
    return np.concatenate([qvel[3:6] * CFG["ang_vel_scale"], gravity, cmd * CMD_SCALE, (qpos[7:] - default) * CFG["dof_pos_scale"],
                           qvel[6:] * CFG["dof_vel_scale"], action, [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]]).astype(np.float32)


def fallen(height, tilt, fall_height=FALL_HEIGHT):
    return (height < fall_height) | (tilt > FALL_TILT)


class Walker:
    def __init__(self, robot="g1", noise=0.0):
        """robot: "g1" or "h1". noise: how much of NOISE is in every reading, of the policy and of whoever watches the log; 0 is perfect sensors."""
        torch.set_num_threads(1)
        cfg, self.noise = config(robot), noise
        self.kp, self.kd, self.default = (np.array(cfg[k], dtype=np.float32) for k in ("kps", "kds", "default_angles"))
        # The crouch is the G1's. On the H1, where no stage uses it, it is no change.
        self.fall_height, self.crouch_pose = (FALL_HEIGHT, CROUCH) if robot == "g1" else (H1_FALL_HEIGHT, 0 * self.default)
        self.model = mujoco.MjModel.from_xml_path(cfg["xml_path"].format(LEGGED_GYM_ROOT_DIR=GYM))
        self.model.opt.timestep = SIM_DT
        self.data, self.scratch = mujoco.MjData(self.model), mujoco.MjData(self.model)
        self.policy = torch.jit.load(cfg["policy_path"].format(LEGGED_GYM_ROOT_DIR=GYM), map_location="cpu")
        self.floor = self.model.geom("floor").id
        self.feet = self.model.jnt_bodyid[[self.model.nu // 2, self.model.nu]].tolist()        # the body each leg's last joint moves, left then right
        self.model.geom_priority[self.floor] = 1            # the floor's friction decides, not the larger of floor and foot
        self.friction, self.torque_limit = self.model.geom_friction[self.floor, 0], self.model.jnt_actfrcrange.copy()
        self.contact_estimate = None        # None: the simulator's contact force. Else (actuated-joint indices, |torque| thresholds) for the two feet.

    def estimate_contact(self, indices, thresholds):
        """Take a foot as down when the named joint's torque exceeds a threshold fit on quiet walking. None restores the simulator force."""
        self.contact_estimate = None if indices is None else (tuple(indices), np.asarray(thresholds, float))

    def reset(self, cmd):
        mujoco.mj_resetData(self.model, self.data)
        self.model.jnt_actfrcrange[:] = self.torque_limit
        self.policy.hidden_state.zero_()
        self.policy.cell_state.zero_()
        self.cmd, self.action, self.target, self.clock = cmd, np.zeros(self.model.nu, dtype=np.float32), self.default, 0
        self.tempo, self.stiffness, self.crouch, self.felt_v = DECIMATION, 1.0, 0.0, np.zeros(3)
        self.rng = np.random.default_rng(0)

    def step(self) -> dict:
        """One control step: ten physics steps of PD torque toward the last joint targets, then a new action. Returns the row to log.

        Besides the command, three things can be set from outside: tempo, how far the gait clock moves per control step (in physics
        steps; 10 is the trained 0.8 s cycle); stiffness, a factor on the PD torques; crouch, how much of the crouch pose is added to the joint targets."""
        d = self.data
        for _ in range(DECIMATION):
            d.ctrl[:] = ((self.target - d.qpos[7:]) * self.kp - d.qvel[6:] * self.kd) * self.stiffness
            mujoco.mj_step(self.model, d)
        self.clock += self.tempo
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
        if self.noise:
            qpos[7:] += self.noise * NOISE[0] * self.rng.uniform(-1, 1, self.model.nu)
            qvel[6:] += self.noise * NOISE[1] * self.rng.uniform(-1, 1, self.model.nu)
            qvel[3:6] += self.noise * NOISE[2] * self.rng.uniform(-1, 1, 3)
        obs = observation(qpos, qvel, self.cmd, self.action, self.clock * SIM_DT, self.default)
        tilt = np.arccos(-obs[5])                                   # the truth, for the fall rule: read before the gravity reading gets its noise
        if self.noise:
            obs[3:6] += np.float32(self.noise * NOISE[3]) * self.rng.uniform(-1, 1, 3).astype(np.float32)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(obs)[None]).numpy()[0]
        self.target = self.action * CFG["action_scale"] + self.default + self.crouch * self.crouch_pose
        row = {"phase": self.clock * SIM_DT % PERIOD / PERIOD, "foot_force": self.foot_forces(), "q": qpos[7:], "qd": qvel[6:],
               "torque": d.qfrc_actuator[6:].copy(), "gyro": qvel[3:6], "gravity": obs[3:6], "height": d.qpos[2], "tilt": tilt}
        felt = self.felt_velocity(row["q"], row["qd"], row["gyro"], row["foot_force"])
        self.felt_v = self.felt_v if felt is None else felt         # in the air: the last velocity felt
        return row | {"felt_v": self.felt_v}

    def foot_forces(self):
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
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                force[self.feet.index(bodies.max())] += wrench[0]
        return force

    def felt_velocity(self, q, qd, gyro, foot_force):
        """The pelvis velocity in its own frame as the legs feel it, from one logged row; None with no foot down.

        A foot that presses on the floor is taken to stand still, so the pelvis moves against that foot's velocity relative to it.
        That follows from the joint angles, the joint speeds and the gyro alone. Feet are weighted by their force."""
        if foot_force.max() < CONTACT_N:
            return None
        s, v, jac = self.scratch, np.zeros(3), np.zeros((3, self.model.nv))
        s.qpos[7:], s.qvel[3:6], s.qvel[6:] = q, gyro, qd             # the scratch pelvis is upright and still: its frame is the world's
        mujoco.mj_kinematics(self.model, s)
        mujoco.mj_comPos(self.model, s)
        for foot, f in zip(self.feet, foot_force):
            mujoco.mj_jacBody(self.model, s, jac, None, foot)
            v -= f * (jac[:, 3:] @ s.qvel[3:])
        return v / foot_force.sum()

    def save(self) -> tuple:
        """All that the coming steps depend on: the physics state with the solver's warm start, the controller's memory, last action and clock, the levers, and where the sensor noise stands."""
        physics = np.empty(mujoco.mj_stateSize(self.model, PHYSICS))
        mujoco.mj_getState(self.model, self.data, physics, PHYSICS)
        return physics, self.policy.hidden_state.clone(), self.policy.cell_state.clone(), self.cmd, self.action, self.target, self.clock, self.tempo, self.stiffness, self.crouch, self.felt_v, self.rng.bit_generator.state

    def load(self, saved):
        physics, hidden, cell, self.cmd, self.action, self.target, self.clock, self.tempo, self.stiffness, self.crouch, self.felt_v, self.rng.bit_generator.state = saved
        mujoco.mj_setState(self.model, self.data, physics, PHYSICS)
        self.policy.hidden_state.copy_(hidden)
        self.policy.cell_state.copy_(cell)

    def push(self, dv, angle):
        """An impulse on the pelvis: its velocity changes by dv (m/s) in the horizontal direction angle (rad, world frame)."""
        self.data.qvel[:2] += dv * np.array([np.cos(angle), np.sin(angle)])


class Episode:
    """A run from a seed, one control step at a time. The seed fixes the command and when and where a mishap strikes.

    push: the pelvis velocity jumps by `strength` m/s in a seeded direction. slip: the floor's friction is `strength` for 2 s.
    weak: a seeded leg joint's torque limit is scaled by `strength` from then on."""

    def __init__(self, walker, seed, mishap=None, strength=None):
        rng = np.random.default_rng(seed)
        walker.reset(rng.uniform(CMD_LOW, CMD_HIGH).astype(np.float32))
        walker.rng = np.random.default_rng([seed, 1])               # the run's sensor noise: its own stream, so the seed's other draws stay as they were
        self.walker, self.mishap, self.strength, self.row = walker, mishap, strength, 0
        self.at, self.angle, self.joint = int(rng.uniform(*MISHAP_S) * CTRL_HZ), rng.uniform(0, 2 * np.pi), 1 + rng.integers(walker.model.nu)

    def step(self) -> dict:
        w, since = self.walker, self.row - self.at
        if self.mishap == "push" and since == 0:
            w.push(self.strength, self.angle)
        w.model.geom_friction[w.floor, 0] = self.strength if self.mishap == "slip" and 0 <= since < SLIP_S * CTRL_HZ else w.friction
        w.model.jnt_actfrcrange[self.joint] = w.torque_limit[self.joint] * (self.strength if self.mishap == "weak" and since >= 0 else 1)
        self.row += 1
        return w.step()

    def save(self) -> tuple:
        return self.row, self.walker.save()

    def load(self, saved):
        self.row = saved[0]
        self.walker.load(saved[1])


def episode(walker, seed, mishap=None, strength=None) -> dict:
    """10 s of an Episode, one row per control step."""
    run = Episode(walker, seed, mishap, strength)
    rows = [run.step() for _ in range(SECONDS * CTRL_HZ)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} | {"cmd": walker.cmd, "mishap_row": run.at}
