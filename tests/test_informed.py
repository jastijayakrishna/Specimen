"""Stage TL: the told network starts as Unitree's, each arm is told what report/notes.md says, and the goals are judged as written."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch

from robot import ageing as ag
from robot import ageing_everyday as el
from robot import informed as tl
from robot import retrained as wr
from robot import simulated
from robot.motors import Motors


@pytest.fixture
def g1() -> Iterator[list[float]]:
    yield simulated.quiet_torques("g1")
    tl.use("g1", None)                              # or the next test's G1 would still walk with this network


def test_each_arm_is_told_what_the_protocol_says() -> None:
    torque, zeros = [2.0] * 12, [0.0] * 24
    life = [{"age": 0.75, "loss": [0.2] + [0.0] * 11, "friction": [0.0] * 11 + [4.0]}]
    fleet = [{"age": 0.75, "loss": [0.1] * 12, "friction": [2.0] * 12}]
    heard = {arm: tl.told(arm, [life], fleet, 0, 1.0, 0.25, torque) for arm in tl.ARMS}
    own, swapped, average = [1.0] + [0.0] * 22 + [2.0], [0.0] * 6 + [1.0] + [0.0] * 10 + [2.0] + [0.0] * 6, [0.5] * 12 + [1.0] * 12
    assert {arm: z.told.round(6).tolist() for arm, z in heard.items()} == {"none": zeros, "today": zeros, "own": own, "wrong leg": swapped, "average": average, "untold": zeros, "untold average": zeros, "untold none": zeros}
    motors = {arm: z.correction and z.correction.correction.loss[0] for arm, z in heard.items()}
    assert motors == {"none": None, "today": 0.2, "own": 0.2, "wrong leg": 0.2, "average": 0.1, "untold": 0.2, "untold average": 0.1, "untold none": None}


@pytest.mark.parametrize(("change", "missed"), [
    ({}, set()), ({"untold": 10}, {"tl1"}), ({"untold": 2}, {"tl2"}), ({"average": 2}, {"tl3"}), ({"untold average": 2}, {"tl3"}), ({"wrong leg": 2}, {"tl4"}),
    ({"today": 2}, {"tl1", "tl5"}), ({"new": 3}, {"tl6"}), ({"hot": 1.1}, {"tl7"}),
])
def test_the_goals_are_met_and_missed_as_written(change: dict[str, Any], missed: set[str]) -> None:
    worn = {"own": 2, "today": 10, "untold": 6} | {k: v for k, v in change.items() if k in tl.ARMS}
    fell = {arm: [[[int(i < (n if age else change.get("new", 0) if arm == "own" else 0)) for i in range(20)] for age in range(4)]] * 10 for arm in tl.ARMS for n in (worn.get(arm, 12),)}
    lives = {arm: [[{"fell": 0, "heat": [change.get("hot", 1.0) if arm == "own" else 1.0]} for _ in el.CHECKS]] * 10 for arm in tl.READERS.values()}
    out = tl.analysed({"torque": [1.0], "falls": fell, "lives": lives, "walks": {}, "brains": {}})
    assert {k for k, met in out["verdicts"].items() if not met} == missed


def test_practice_readings_are_as_wrong_as_real_ones(g1: list[float]) -> None:
    share, errors = tl.mistakes("g1")
    assert share == 0.25 and set(errors) == set(el.CHECKS) and all(e.shape == (24, 24) for e in errors.values())
    condition, loss, friction = tl.practised("g1", 229_000_001, g1)
    again = tl.practised("g1", 229_000_001, g1)
    assert condition == again[0] and (loss == again[1]).all() and (friction == again[2]).all()
    assert condition["push"] >= el.PUSH[0] and "engine" not in condition and all(f["kind"] != "play" for f in condition["faults"])


@pytest.mark.sim
def test_the_told_network_starts_as_unitrees_and_can_hear(g1: list[float]) -> None:
    weights = tl.widened(wr.shipped("g1")[0], 12)
    own, copy = tl.use("g1", None).policy, tl.Told(weights, 12)
    for state in (own.hidden_state, own.cell_state):
        state.zero_()
    rows = torch.from_numpy(np.random.default_rng(0).normal(size=(20, 1, 47)).astype(np.float32))
    copy.told = np.ones(24, np.float32)
    for x in rows:
        with torch.no_grad():
            assert copy(x).numpy() == pytest.approx(own(x).numpy(), abs=1e-5)
    deaf = copy(rows[0])
    with torch.no_grad():
        dict(copy.net.named_parameters())["memory.weight_ih_l0"][:, 47:] = 0.5
    assert not torch.allclose(copy(rows[0]), deaf, atol=1e-2)


@pytest.mark.sim
def test_practice_records_what_the_network_did(g1: list[float]) -> None:
    brain, seeds = (tl.widened(wr.shipped("g1")[0], 12), wr.shipped("g1")[1]), [229_000_001]
    (score, fell), = tl.tried(("g1", brain, None, seeds, g1), True)
    seen, = tl.tried(("g1", brain, np.zeros(12), seeds, g1), True)
    untold, = tl.tried(("g1", brain, np.zeros(12), seeds, g1), False)
    assert (seen["score"], seen["fell"]) == (score, fell) and seen["obs"].shape[1] == 71 and seen["truth"].shape[1] == 46
    _, loss, friction = tl.practised("g1", seeds[0], g1)
    assert (seen["obs"][:, 47:] == tl.message(loss, friction, g1)).all() and not untold["obs"][:, 47:].any()
    assert (seen["obs"][:, :47] == untold["obs"][:, :47]).all()
    with torch.no_grad():
        copy = wr.Net(brain[0], 71, 12)(torch.from_numpy(wr.cut(seen["obs"])).transpose(0, 1), torch.from_numpy(seen["memory"]))
    assert copy.transpose(0, 1).reshape(-1, 12)[: len(seen["obs"])].numpy() == pytest.approx(seen["mean"], abs=1e-4)


@pytest.mark.sim
def test_the_motors_friction_holds_the_right_joint_in_mujoco(g1: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    walker = tl.use("g1", None)
    home, m, held = tl.Home(), walker.model, np.eye(12)[3] * 1000.0
    before, soft = m.dof_frictionloss.copy(), (m.dof_solref[6:18].copy(), m.dof_solimp[6:18].copy())
    m.dof_solref[6:18], m.dof_solimp[6:18] = tl.FIRM
    monkeypatch.setattr(Motors, "__call__", lambda self, m, d: (home.brake(m, held), home.advance(m, d)))
    walker.advance = Motors(home, "g1", g1)
    run = wr.Episode(walker, 1)
    start = walker.data.qpos[7:].copy()
    for _ in range(10):
        run.step()
    moved = np.abs(walker.data.qpos[7:] - start)
    m.dof_solref[6:18], m.dof_solimp[6:18] = soft
    assert moved[3] < 0.01 < moved[0] and (m.dof_frictionloss == before).all()


@pytest.mark.sim
def test_the_unchanged_network_falls_as_unitrees_does_in_the_test(g1: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ag, "PUSHES", 3)
    body = ag.life(np.random.default_rng(1), "g1", g1, 229_000_002)
    condition = el.day("g1", 229_000_000, 0, body, g1, 102, 1.0)
    z = tl.correcting([0.1] * 12, g1, 0.25, g1, True)
    brain = tl.widened(wr.shipped("g1")[0], 12), wr.shipped("g1")[1]
    assert tl.pushed(("g1", brain, condition, z)) == tl.pushed(("g1", None, condition, z)) == el.tried(("g1", tl.BASE, condition, z.correction))
