"""The PhysX robot is the MuJoCo robot in another engine: same body, exact repeats, faults that carry over, and damage MuJoCo's twin lacks."""

from typing import Any

import mujoco
import numpy as np
import pytest

from robot import stethoscope as st
from robot.core import build_episode

pytest.importorskip("sapien")
pytestmark = pytest.mark.sim


def walked(robot: str, *faults: dict[str, Any], rows: int = 60) -> tuple[Any, np.ndarray]:
    walker = st.damaged(robot, {"kind": "healthy", "joint": None, "engine": "physx", "faults": list(faults)})
    run = build_episode(walker, 5, None, True)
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


@pytest.mark.parametrize("fault", [{"joint": 3, "kind": "play", "level": 0.05}, {"joint": None, "kind": "delay", "level": 8},
                                   {"joint": 3, "kind": "bend", "level": 0.1, "direction": 0.0}, {"joint": 3, "kind": "offset", "level": 0.1}])
def test_damage_the_twin_cannot_represent_changes_the_walk_and_leaves_with_the_robot(fault: dict[str, Any]) -> None:
    healthy = walked("g1", rows=30)[1]
    assert not np.array_equal(healthy, walked("g1", fault, rows=30)[1])
    assert np.array_equal(healthy, walked("g1", rows=30)[1])


def test_damage_is_felt_after_another_robot_was_simulated_in_the_same_process() -> None:
    """The engine once kept the first G1 when an H1 had run in MuJoCo in between: a worn G1 then walked like a healthy one."""
    healthy = walked("g1", rows=30)[1]
    st.damaged("h1", {"kind": "healthy", "joint": None})
    assert not np.array_equal(healthy, walked("g1", {"joint": 3, "kind": "play", "level": 0.05}, rows=30)[1])


def test_an_engine_that_lacks_a_change_refuses_it() -> None:
    with pytest.raises(ValueError, match="PhysX only"):
        st.damaged("g1", {"kind": "play", "joint": 3, "faults": [{"joint": 3, "kind": "play", "level": 0.05}]})
    walker = st.damaged("g1", {"kind": "healthy", "joint": None, "engine": "physx", "benign": {"slope": 2.0, "direction": 0.0}})
    with pytest.raises(ValueError, match="slope"):
        build_episode(walker, 5, None, True).step()
