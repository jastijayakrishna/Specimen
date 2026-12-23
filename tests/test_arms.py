"""The worn G1 with free arms: still arms are the old robot, and a practice push picked up at its alarm ends as the whole run does."""

import numpy as np
import pytest

from robot import ageing as ag
from robot import arms as am
from robot import stethoscope as st
from robot.checkpoint import read_json

pytestmark = pytest.mark.sim


def test_a_network_that_says_nothing_leaves_the_arms_still_and_a_restored_practice_push_ends_as_the_whole_run() -> None:
    theta = np.array(read_json(am.HEALTHY)["theta"])
    theta[-8 * 17 :] = 0                                            # its output layer
    torque, rng, seen = st.quiet_torques("g1"), np.random.default_rng(5), set()
    for c in range(5):
        worn = ag.aged(am.free(ag.life(rng, "g1", torque, c)), 1.0, torque, rng)
        worn = {k: v for k, v in worn.items() if k != "engine"} | {"faults": [f for f in worn["faults"] if f["kind"] != "play"]}
        whole = ag.pushed(("g1", worn, None, True, 232_000_000 + c))
        assert ag.pushed(("g1", worn, None, True, 232_000_000 + c), am.network(theta)) == whole
        at = am.case((worn, 232_000_000 + c))
        if at is not None:
            assert (am.score(at, am.network(theta)) < 1.5) == whole[0]
            seen.add(whole[0])
    assert seen == {0, 1}


def test_the_arms_go_out_to_both_sides_and_come_back() -> None:
    walker = st.damaged("g1", {"kind": "healthy", "joint": None, "arms": True})
    walker.reset(np.zeros(3, np.float32))
    for k, side in ((0, 1.0), (60, 1.0), (75, 0.0), (76, 0.0)):
        am.Out()(walker, {}, k)
        hands = [walker.arm_target[1], -walker.arm_target[5]]
        assert hands == [am.OPEN * side] * 2 and np.count_nonzero(walker.arm_target) == 2 * side
