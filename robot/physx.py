"""The same robot in PhysX, the engine family Unitree trained these walkers in, instead of MuJoCo: `PhysX.advance` takes the place of
`mujoco.mj_step`. Each run's first step builds a fresh scene from the MuJoCo model, so every change made to the model (masses, motor
strength, friction, floor, links) carries over and nothing of an earlier run does. Contacts, joint limits, dry friction and integration
are PhysX's. MuJoCo's `data` holds the PhysX state after each step, so the same code senses, controls and judges both robots."""

import warnings
from typing import Any

import mujoco
import numpy as np

with warnings.catch_warnings():                 # it warns about a package that is not needed here
    warnings.filterwarnings("ignore", message="pinnochio")
    import sapien
    from sapien import physx

GRAVITY: Any = np.array([0, 0, -9.81], np.float32)
ITERATIONS = (32, 4)            # solver iterations, position and velocity: with the trainer's 4 and 1 the healthy G1 falls in 1 of 4 quiet walks
STICK = 1e4                     # N m s/rad with which dry friction holds a still joint, up to its limit
HALF = np.sqrt(0.5)


def pose(p: Any, q: Any = (1, 0, 0, 0)) -> Any:
    place: Any = np.asarray(p, np.float32), np.asarray(q, np.float32)
    return sapien.Pose(*place)


def rotation(quat: np.ndarray) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, quat)  # type: ignore[attr-defined]
    return out.reshape(3, 3)


class PhysX:
    def __init__(self, walker: Any) -> None:
        physx.set_scene_config(gravity=GRAVITY, bounce_threshold=0.5, enable_tgs=True, enable_enhanced_determinism=True)
        physx.set_body_config(solver_position_iterations=ITERATIONS[0], solver_velocity_iterations=ITERATIONS[1], sleep_threshold=0.0)
        physx.set_shape_config(contact_offset=0.01, rest_offset=0.0)
        self.walker = walker

    def shape(self, m: Any, g: int, material: Any) -> Any:
        kind, size, place = m.geom_type[g], m.geom_size[g], pose(m.geom_pos[g], m.geom_quat[g])
        out: Any
        if kind == mujoco.mjtGeom.mjGEOM_MESH:  # type: ignore[attr-defined]
            mesh = m.geom_dataid[g]
            vertices = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            out = physx.PhysxCollisionShapeConvexMesh(vertices=vertices, scale=[1.0, 1.0, 1.0], material=material)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:  # type: ignore[attr-defined]
            out = physx.PhysxCollisionShapeSphere(radius=float(size[0]), material=material)
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:  # type: ignore[attr-defined]     # PhysX's lies along x, MuJoCo's along z
            out, place = physx.PhysxCollisionShapeCylinder(radius=float(size[0]), half_length=float(size[1]), material=material), place * pose([0, 0, 0], [HALF, 0, HALF, 0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:  # type: ignore[attr-defined]
            out, place = physx.PhysxCollisionShapeCapsule(radius=float(size[0]), half_length=float(size[1]), material=material), place * pose([0, 0, 0], [HALF, 0, HALF, 0])
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:  # type: ignore[attr-defined]
            out = physx.PhysxCollisionShapeBox(half_size=size.astype(np.float32), material=material)
        else:
            raise ValueError(f"no PhysX shape for geom {g}")
        out.local_pose = place
        return out

    def build(self, m: Any, d: Any) -> None:
        system = physx.PhysxCpuSystem()
        system.timestep = m.opt.timestep
        self.scene = sapien.Scene([system])
        grip = float(m.geom_friction[self.walker.floor, 0])         # the floor's friction decides, as in the MuJoCo robot
        material = physx.PhysxMaterial(grip, grip, 0.0)
        ground, plane = physx.PhysxRigidStaticComponent(), physx.PhysxCollisionShapePlane(material)
        plane.local_pose = pose([0, 0, 0], [HALF, 0, -HALF, 0])
        ground.attach(plane)
        floor = sapien.Entity()
        floor.add_component(ground)
        self.scene.add_entity(floor)
        self.links: list[Any] = [None]
        for b in range(1, m.nbody):
            parent = int(m.body_parentid[b])
            link = physx.PhysxArticulationLinkComponent(self.links[parent])
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    link.attach(self.shape(m, g, material))
            link.mass, link.inertia = float(m.body_mass[b]), m.body_inertia[b].astype(np.float32)
            link.cmass_local_pose = pose(m.body_ipos[b], m.body_iquat[b])
            link.max_depenetration_velocity = 1.0
            link.linear_damping = link.angular_damping = 0.0
            link.max_angular_velocity = link.max_linear_velocity = 1000.0
            if parent and m.body_jntnum[b] == 0:
                link.joint.type, link.joint.pose_in_parent = "fixed", pose(m.body_pos[b], m.body_quat[b])
            elif parent:
                j, dof = int(m.body_jntadr[b]), int(m.body_dofadr[b])
                turn, along = np.zeros(4), np.zeros(4)
                mujoco.mju_quatZ2Vec(turn, m.jnt_axis[j])  # type: ignore[attr-defined]
                mujoco.mju_mulQuat(along, turn, np.array([HALF, 0, -HALF, 0]))  # type: ignore[attr-defined]     # PhysX's x axis onto the joint's
                child, joint = pose(m.jnt_pos[j], along), link.joint
                joint.name, joint.type = m.joint(j).name, "revolute"
                joint.pose_in_child, joint.pose_in_parent = child, pose(m.body_pos[b], m.body_quat[b]) * child
                joint.limit = m.jnt_range[j].astype(np.float32)
                joint.armature, joint.friction = np.array([m.dof_armature[dof]], np.float32), 0.0
                joint.set_drive_velocity_target(0.0)
            self.links.append(link)
        for link in self.links[1:]:
            entity = sapien.Entity()
            entity.add_component(link)
            if link is self.links[1]:
                entity.pose = pose(d.qpos[:3], d.qpos[3:7])
            self.scene.add_entity(entity)
        self.robot = self.links[1].articulation
        names = [j.name for j in self.robot.active_joints]
        self.order = np.array([names.index(m.joint(j).name) for j in range(1, m.njnt)])        # MuJoCo's joints in PhysX's order
        self.back = np.argsort(self.order)
        self.robot.set_qpos(d.qpos[7:][self.back].astype(np.float32))
        self.robot.set_qvel(d.qvel[6:][self.back].astype(np.float32))
        self.robot.set_root_angular_velocity((rotation(d.qpos[3:7]) @ d.qvel[3:6]).astype(np.float32))
        self.robot.set_root_linear_velocity(d.qvel[:3].astype(np.float32))
        self.limit, self.gain, self.damping, self.com = m.jnt_actfrcrange[1:].T.copy(), m.actuator_gainprm[:, 0].copy(), m.dof_damping[6:].copy(), m.body_ipos[1].copy()
        self.armature, self.gap = m.dof_armature[6:].tolist(), {j: (0.0, 0.0) for j in self.walker.play}      # each worn gear's motor: angle and speed inside its play
        self.joints = [self.links[b].joint for b in m.jnt_bodyid[1:]]
        self.brake(m, m.dof_frictionloss[6:])

    def delivered(self, m: Any, torque: np.ndarray) -> np.ndarray:
        """The torque that reaches the joints: with gear play, none while the motor crosses the play after its torque reverses."""
        out, dt = torque.tolist(), m.opt.timestep
        for j, width in self.walker.play.items():
            (angle, speed), pull = self.gap[j], out[j]
            if (angle if pull > 0 else -angle if pull < 0 else 0.0) >= width:
                speed = 0.0
            else:
                out[j] = 0.0
                speed += pull / self.armature[j] * dt
                angle = min(max(angle + speed * dt, -width), width)
            self.gap[j] = angle, speed
        return np.array(out)

    def brake(self, _: Any, friction: np.ndarray) -> None:
        """Set the dry friction of the first joints: a brake with a torque limit."""
        for joint, limit in zip(self.joints, friction.tolist(), strict=False):
            joint.set_drive_property(0.0, STICK, limit, "force")

    def advance(self, m: Any, d: Any) -> None:
        if d.time == 0:
            self.build(m, d)
        torque = np.minimum(np.maximum(self.gain * d.ctrl, self.limit[0]), self.limit[1])
        d.qfrc_actuator[6:] = torque
        if self.gap:
            torque = self.delivered(m, torque)
        self.robot.set_qf((torque - self.damping * d.qvel[6:])[self.back].astype(np.float32))
        push = d.xfrc_applied[1, :3]
        if push.any():
            self.links[1].add_force_torque(push.astype(np.float32), np.zeros(3, np.float32))
        self.scene.step()
        root = self.robot.get_root_pose()
        quat = np.asarray(root.q, float)                        # normalised in double precision: in single, an upright robot's tilt was not a number
        d.qpos[:3], d.qpos[3:7] = root.p, quat / np.sqrt(quat.dot(quat))
        rot, (x, y, z) = rotation(d.qpos[3:7]), (spin := self.robot.get_root_angular_velocity())
        a, b, c = rot @ self.com                                # PhysX gives the centre of mass's velocity: less spin × com, the pelvis's
        d.qvel[:3] = self.robot.get_root_linear_velocity() - np.array([y * c - z * b, z * a - x * c, x * b - y * a])
        d.qvel[3:6] = rot.T @ spin
        d.qpos[7:], d.qvel[6:] = self.robot.get_qpos()[self.order], self.robot.get_qvel()[self.order]
        d.time += m.opt.timestep
