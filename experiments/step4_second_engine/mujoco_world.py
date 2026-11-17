"""PickCube-v1 on a second physics engine: ManiSkill's Panda, drives, cube, table and success rule, rebuilt in MuJoCo.

One object is both the env and the recorder that catch.policy.rollout expects, and answers the few ManiSkill and
SAPIEN calls the Catch mishaps make, so rollout, Bump and Drop run on it unchanged. Every episode starts from the
state a ManiSkill reset gives for the same seed. CPU only, no rendering. Recorded and scored by experiments/step4_second_engine/run.py.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import sapien

from catch.policy import make_policy_env
from catch.sim import rigid
from catch.world import CONTACT_N, CTRL_HZ, SIM_DT, SIM_HZ

JOB = "PickCube-v1"
SUBSTEPS = 10                             # MuJoCo steps of 1 ms per 10 ms row
# Time constant of MuJoCo's soft contacts and joint limits, the shortest it takes at this step. Its default of 20 ms lets the fingers sink 15 mm into the cube.
CONTACT_S = 2 * SIM_DT / SUBSTEPS
TABLE_HEIGHT = 0.9196429                  # mani_skill/utils/scene_builder/table/scene_builder.py
GRASP_COS = np.cos(np.radians(85))        # Panda.is_grasping: the push on a finger points within 85 degrees of its opening direction
STATIC_RAD_S = 0.2                        # PickCubeEnv.evaluate: the arm counts as still below this joint speed
BOX = mujoco.mjtGeom.mjGEOM_BOX


def build(u) -> mujoco.MjModel:
    """ManiSkill env u as a MuJoCo model: its robot file, the drives it set, its cube and its friction."""
    urdf = Path(u.agent.urdf_path)
    # Without these two switches MuJoCo drops the mesh folders and folds the hand, its tip frame and other fixed links into link 7.
    compiler = f'<mujoco><compiler meshdir="{urdf.parent.as_posix()}" strippath="false" fusestatic="false"/></mujoco>'
    spec = mujoco.MjSpec.from_string(urdf.read_text().replace("</robot>", compiler + "</robot>"))
    spec.option.timestep = SIM_DT / SUBSTEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST      # integrates the drives' damping implicitly, as PhysX does
    spec.body("panda_link0").pos = u.agent.robot.pose.p[0].numpy()
    for pair in ET.parse(urdf.with_suffix(".srdf")).iter("disable_collisions"):
        if pair.get("reason") == "Default":                               # the pairs SAPIEN stops from colliding
            spec.add_exclude(bodyname1=pair.get("link1"), bodyname2=pair.get("link2"))
    for body in spec.bodies[1:]:
        body.gravcomp = 1                                                 # ManiSkill switches gravity off for the robot's links
    for joint, drive in zip(spec.joints, u.agent.robot._objs[0].active_joints):
        joint.damping, joint.actfrclimited = 0, False                     # read from the URDF by MuJoCo, not used by SAPIEN
        joint.solref_limit[0] = CONTACT_S
        motor = spec.add_actuator(trntype=mujoco.mjtTrn.mjTRN_JOINT, target=joint.name, forcerange=[-drive.force_limit, drive.force_limit])
        motor.set_to_position(kp=drive.stiffness, kv=drive.damping)

    world = spec.worldbody
    world.add_geom(type=BOX, size=[1.209 / 2, 2.418 / 2, TABLE_HEIGHT / 2], pos=[-0.12, 0, -TABLE_HEIGHT / 2])      # the table, top at z = 0
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, -TABLE_HEIGHT])      # the floor, endless
    cube = world.add_body(name="cube")
    cube.add_freejoint()
    cube.add_geom(type=BOX, size=[u.cube_half_size] * 3, mass=rigid(u.cube).mass)
    plain = rigid(u.cube).collision_shapes[0].physical_material.static_friction
    pad = u.agent.urdf_config["_materials"]["gripper"]["static_friction"]
    for geom in spec.geoms:
        # PhysX averages the friction of the two materials in a contact; MuJoCo takes the larger.
        geom.friction[0] = (plain + pad) / 2 if "finger" in geom.parent.name else plain
        geom.solref[0] = CONTACT_S
    return spec.compile()


class Body:
    """One MuJoCo body behind the SAPIEN calls of the Catch mishaps."""

    def __init__(self, world, name):
        self.world, self.id = world, world.m.body(name).id
        self._objs = [self]

    @property
    def pose(self):
        return sapien.Pose(self.world.d.xpos[self.id], self.world.d.xquat[self.id])

    def set_pose(self, pose):                 # the cube only: its free joint comes after the robot's 9 joints
        self.world.d.qpos[9:] = np.concatenate([pose.p, pose.q])
        mujoco.mj_kinematics(self.world.m, self.world.d)

    def find_component_by_type(self, _):
        return self

    def set_linear_velocity(self, v):
        self.world.d.qvel[9:12] = v

    def set_angular_velocity(self, v):
        self.world.d.qvel[12:] = v


class MujocoWorld:
    def __init__(self):
        self.ms = make_policy_env(JOB)        # ManiSkill, kept open for its seeded start states
        u = self.ms.unwrapped
        self.m = build(u)
        self.d = mujoco.MjData(self.m)
        arm, gripper = (u.agent.controller.controllers[k] for k in ("arm", "gripper"))
        self.arm_step = arm.action_space_high.numpy()
        self.grip_low, self.grip_high = float(gripper.action_space_low), float(gripper.action_space_high)
        self.goal_thresh = u.goal_thresh
        self.tcp, self.left, self.right = (Body(self, f"panda_{n}") for n in ("hand_tcp", "leftfinger", "rightfinger"))
        self.objects = [Body(self, "cube")]
        ids = np.arange(self.m.nbody)
        self.robot = (0 < ids) & (ids < self.objects[0].id)               # body 0 is the world, the cube comes after the robot's links
        self.kd = -self.m.actuator_biasprm[:7, 2]

    @property
    def unwrapped(self):
        return self
    u = agent = unwrapped                     # rec.u.agent.tcp and env.unwrapped, as the mishaps and rollout write them

    def is_grasping(self, obj):
        return [self.grasp]

    def close(self):
        self.ms.close()

    def reset(self, seed, options):
        self.ms.reset(seed=seed, options=options)
        u = self.ms.unwrapped
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = np.concatenate([u.agent.robot.get_qpos()[0], u.cube.pose.raw_pose[0]])
        self.goal = u.goal_site.pose.p[0].numpy()
        mujoco.mj_kinematics(self.m, self.d)
        self.grasp = False
        return self.obs(), {}

    def start(self):
        self.rows = {k: [] for k in ("q", "qd", "target", "joint_torque", "fingertip_force", "robot_contact_n", "grasp", "obj_contact_n")}
        self.success = []

    def obs(self):
        """The state vector of ManiSkill's PickCube-v1, in its order."""
        d, tcp, cube = self.d, self.tcp.id, self.d.qpos[9:]
        return np.concatenate([d.qpos[:9], d.qvel[:9], [self.grasp], d.xpos[tcp], d.xquat[tcp], self.goal, cube,
                               cube[:3] - d.xpos[tcp], self.goal - cube[:3]]).astype(np.float32)

    def step(self, action):
        """One 20 Hz control step of ManiSkill's pd_joint_delta_pos: the arm's targets are steps from its current joint angles."""
        m, d = self.m, self.d
        a = np.clip(action, -1, 1)
        d.ctrl[:7] = d.qpos[:7] + self.arm_step * a[:7]
        d.ctrl[7:] = (self.grip_high + self.grip_low) / 2 + (self.grip_high - self.grip_low) / 2 * a[7]
        for _ in range(SIM_HZ // CTRL_HZ):
            torque, push, v = np.zeros(7), np.zeros((m.ngeom, m.ngeom, 3)), d.qvel[:7].copy()
            for _ in range(SUBSTEPS):
                mujoco.mj_step(m, d)
                torque += d.qfrc_actuator[:7]
                # Each contact's normal force, the sum over the four edges of its friction pyramid, on its first geom.
                # PhysX reports contacts without their friction too.
                con = d.contact
                normal = d.efc_force[con.efc_address[:, None] + np.arange(4)].sum(axis=1)
                np.subtract.at(push, tuple(con.geom.T), normal[:, None] * con.frame[:, :3])
            mujoco.mj_kinematics(m, d)
            # The implicit integrator applies the drives' damping at each step's new speed, not at the old one.
            self.log((torque - self.kd * (d.qvel[:7] - v)) / SUBSTEPS, push / SUBSTEPS)
        ok = np.linalg.norm(self.goal - d.qpos[9:12]) <= self.goal_thresh and np.abs(d.qvel[:7]).max() <= STATIC_RAD_S
        return self.obs(), 0.0, False, False, {"success": ok}

    def log(self, torque, push):
        """One 100 Hz row. torque: the arm drives' mean torque over the row. push[i, j]: mean force on geom i from geom j, world frame."""
        m, d = self.m, self.d
        robot_n = obj_n = 0.0
        tips = {self.left.id: np.zeros(3), self.right.id: np.zeros(3)}                # force on each finger from outside the robot
        squeeze = {self.left.id: np.zeros(3), self.right.id: np.zeros(3)}             # the cube's part of it
        for pair in np.argwhere(push.any(axis=2)):
            force, (b0, b1) = push[tuple(pair)], m.geom_bodyid[pair]
            if self.robot[b0] and self.robot[b1]:
                continue
            size = np.linalg.norm(force)
            if not self.robot[b0] and not self.robot[b1]:
                obj_n += size
                continue
            robot_n += size
            link, other, force = (b0, b1, force) if self.robot[b0] else (b1, b0, -force)
            if link in tips:
                tips[link] += force
                if other == self.objects[0].id:
                    squeeze[link] += force
        opening = {self.left.id: d.xmat[self.left.id, [1, 4, 7]], self.right.id: -d.xmat[self.right.id, [1, 4, 7]]}
        self.grasp = all(np.linalg.norm(f) >= CONTACT_N and opening[k] @ f >= GRASP_COS * np.linalg.norm(f) for k, f in squeeze.items())
        r = self.rows
        r["q"].append(d.qpos[:9].astype(np.float32))
        r["qd"].append(d.qvel[:9].astype(np.float32))
        r["target"].append(d.ctrl.astype(np.float32))
        r["joint_torque"].append(torque.astype(np.float32))
        r["fingertip_force"].append(np.array([np.linalg.norm(f) for f in tips.values()], dtype=np.float32))
        r["robot_contact_n"].append(np.float32(robot_n))
        r["obj_contact_n"].append(np.array([obj_n], dtype=np.float32))
        r["grasp"].append(np.array([self.grasp]))

    def on_control_step(self, action, info):
        self.success.append(bool(info["success"]))

    def episode(self) -> dict:
        return {**{k: np.stack(v) for k, v in self.rows.items()}, "success": np.array(self.success)}
