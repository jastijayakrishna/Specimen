"""The simulated robot: Unitree's walker with weak motors, stiff joints, wrong encoder zeros and loose gears, and its quiet walk."""

from typing import Any

import mujoco
import numpy as np

from robot.core import HORIZON, SETTINGS, realistic_walker
from robot.motors import Motors
from robot.paths import DATA
from robot.walker import Episode, fallen

ROOT = DATA / "stethoscope"                       # where long runs save as they go (named by an earlier stage; old runs can still be resumed)
STRENGTH = 1.25                                   # every push, m/s of impulse per kg: the maker's robot falls on about half of them
DANGER = 0.10                                     # a robot is dangerous if it falls on at least 10 points more pushes

worker: dict[str, Any] = {}


def carry(m: Any, kg: float, place: list[float]) -> None:
    """Fix a point mass to the trunk, at a place in the trunk's own frame."""
    axes, apart = np.zeros(9), np.array(place) - m.body_ipos[1]
    mujoco.mju_quat2Mat(axes, m.body_iquat[1])  # type: ignore[attr-defined]
    spread, whole = axes.reshape(3, 3), m.body_mass[1] + kg
    inertia = spread * m.body_inertia[1] @ spread.T + m.body_mass[1] * kg / whole * (apart @ apart * np.eye(3) - np.outer(apart, apart))
    size, turn = np.linalg.eigh(inertia)
    turn[:, 2] *= np.sign(np.linalg.det(turn))
    mujoco.mju_mat2Quat(m.body_iquat[1], turn.ravel())  # type: ignore[attr-defined]
    m.body_ipos[1], m.body_inertia[1], m.body_mass[1] = m.body_ipos[1] + kg / whole * apart, size, whole


def damaged(robot: str, condition: dict[str, Any]) -> Any:
    """This process's walker, made the robot that `condition` describes: its build (`benign`), its faults, and the engine it runs in."""
    if worker.get("robot") != robot:
        walker, _ = realistic_walker(robot)
        m = walker.model
        dofs = m.jnt_dofadr[m.actuator_trnid[: walker.legs, 0]]
        worker.update(robot=robot, walker=walker, dofs=dofs, friction=m.dof_frictionloss[dofs].copy(), default=walker.default.copy(), mu=walker.friction,
                      mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), com=m.body_ipos[1].copy(), axes=m.body_iquat[1].copy())
    w, m, dofs, build = worker["walker"], worker["walker"].model, worker["dofs"], condition.get("benign", {})
    m.actuator_gainprm[: w.legs, 0] = 1.0
    m.dof_frictionloss[dofs] = worker["friction"]
    w.default, w.play = worker["default"].copy(), {}
    w.friction = worker["mu"] * build.get("floor", 1.0)
    scale = np.random.default_rng(build["masses"]).uniform(0.9, 1.1, m.nbody) if "masses" in build else np.ones(m.nbody)
    m.body_mass[:], m.body_inertia[:] = worker["mass"] * scale, worker["inertia"] * scale[:, None]
    m.body_ipos[1], m.body_iquat[1] = worker["com"], worker["axes"]
    if "carried" in condition:
        carry(m, *condition["carried"])
    for f in condition.get("faults", []):
        j = f["joint"]
        if f["kind"] == "strength":
            m.actuator_gainprm[j, 0] = f["level"]
        elif f["kind"] == "friction":
            m.dof_frictionloss[dofs[j]] += f["friction_nm"]
        elif f["kind"] == "offset":                     # the joint's encoder reads `level` rad too high: the policy and the PD loop both see it
            w.default[j] -= f["level"]
        elif f["kind"] == "play":                       # gear play: the motor turns freely over `level` rad either way before it pulls the joint
            w.play[j] = f["level"]
        else:
            raise ValueError(f"unknown fault: {f['kind']}")
    if w.play and condition.get("engine") is None:
        raise ValueError("gear play is simulated in PhysX only")
    w.advance = mujoco.mj_step if condition.get("engine") is None else engine().advance  # type: ignore[attr-defined]
    if condition.get("motors"):                         # realistic ones; the robot runs in PhysX
        w.advance = Motors(engine(), robot, quiet_torques(robot))
    mujoco.mj_setConst(m, w.data)  # type: ignore[attr-defined]  # MuJoCo's constants derived from the masses, as changed (the data is reset after)
    return w


def engine() -> Any:
    """The PhysX robot, one engine per walker; imported here because PhysX is an optional dependency."""
    if worker.get("engine", (None,))[0] is not worker["walker"]:
        from robot.physx import PhysX
        worker["engine"] = (worker["walker"], PhysX(worker["walker"]))
    return worker["engine"][1]


def quiet_torques(robot: str) -> list[float]:
    """Each leg joint's mean |torque| in healthy quiet walking (N m), the mean of quiet_torque over seeds 0 to 4: the unit of friction."""
    return SETTINGS[robot]["quiet_torque"]


def quiet_torque(robot: str, seed: int) -> np.ndarray:
    """Each leg joint's mean |torque| over one healthy quiet walk."""
    run = Episode(damaged(robot, {}), seed)
    return np.mean([np.abs(run.step()["torque"]) for _ in range(HORIZON)], 0)


def walk(robot: str, condition: dict[str, Any], seed: int) -> bool:
    """One quiet walk: whether it fell."""
    walker = damaged(robot, condition)
    run = Episode(walker, seed)
    for _ in range(HORIZON):
        row = run.step(observe=False)
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return True
    return False
