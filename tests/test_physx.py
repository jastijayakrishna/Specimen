"""The PhysX robot is the MuJoCo robot in another engine: same body, exact repeats, and faults that carry over."""

from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from robot import simulated
from robot.walker import Episode

pytest.importorskip("sapien")
pytestmark = pytest.mark.sim


def walked(robot: str, *faults: dict[str, Any], rows: int = 60) -> tuple[Any, np.ndarray]:
    walker = simulated.damaged(robot, {"kind": "healthy", "joint": None, "engine": "physx", "faults": list(faults)})
    run = Episode(walker, 5)
    for _ in range(rows):
        run.step(observe=False)
    return walker, walker.data.qpos.copy()


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_a_physx_robot_walks_repeats_exactly_and_stands_where_mujoco_puts_its_links(robot: str) -> None:
    walker, first = walked(robot)
    links = walker.advance.__self__.links
    mujoco.mj_kinematics(walker.model, walker.data)  # type: ignore[attr-defined]
    assert first[2] > walker.fall_height and abs(np.linalg.norm(first[3:7]) - 1) < 1e-12
    assert np.abs(np.array([x.entity_pose.p for x in links[1:]]) - walker.data.xpos[1:]).max() < 1e-3
    assert np.array_equal(first, walked(robot)[1])


@pytest.mark.parametrize("fault", [{"joint": 3, "kind": "strength", "level": 0.6}, {"joint": 3, "kind": "friction", "friction_nm": 5.0},
                                   {"joint": 3, "kind": "play", "level": 0.05}, {"joint": 3, "kind": "offset", "level": 0.1}])
def test_every_fault_changes_the_walk_and_leaves_with_the_robot(fault: dict[str, Any]) -> None:
    healthy = walked("g1", rows=30)[1]
    assert not np.array_equal(healthy, walked("g1", fault, rows=30)[1])
    assert np.array_equal(healthy, walked("g1", rows=30)[1])


def test_a_loose_gear_passes_no_torque_until_its_motor_has_crossed_the_play_either_way() -> None:
    from robot.physx import PhysX
    for way in (50.0, -50.0):
        gear: Any = SimpleNamespace(walker=SimpleNamespace(play={0: 0.01}), armature=[1.0], gap={0: (0.0, 0.0)})
        got = [PhysX.delivered(gear, SimpleNamespace(opt=SimpleNamespace(timestep=0.002)), np.array([t, 7.0])).tolist() for t in [way] * 20 + [-way] * 20]
        lost = [t == 0 for t, _ in got]
        assert lost == [True] * 10 + [False] * 10 + [True] * 14 + [False] * 6           # half the play from the middle, all of it after a reversal
        assert got[19] == [way, 7.0] and got[39] == [-way, 7.0]


def test_every_joint_gets_its_own_friction() -> None:
    walker, _ = walked("g1", rows=1)
    engine, friction = walker.advance.__self__, np.arange(1.0, 13.0)
    engine.brake(walker.model, friction)
    assert [engine.links[b].joint.force_limit for b in walker.model.jnt_bodyid[1:]] == friction.tolist()


def test_damage_is_felt_after_another_robot_was_simulated_in_the_same_process() -> None:
    """The engine once kept the first G1 when an H1 had run in MuJoCo in between: a worn G1 then walked like a healthy one."""
    healthy = walked("g1", rows=30)[1]
    simulated.damaged("h1", {"kind": "healthy", "joint": None})
    assert not np.array_equal(healthy, walked("g1", {"joint": 3, "kind": "play", "level": 0.05}, rows=30)[1])


def test_a_fault_that_would_be_ignored_is_refused() -> None:
    with pytest.raises(ValueError, match="PhysX only"):
        simulated.damaged("g1", {"faults": [{"joint": 3, "kind": "play", "level": 0.05}]})
    with pytest.raises(ValueError, match="unknown fault"):
        simulated.damaged("g1", {"faults": [{"joint": 3, "kind": "bend", "level": 0.1}]})
