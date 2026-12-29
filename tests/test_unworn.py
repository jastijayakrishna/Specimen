"""Stage NW: the practice robots are Stage TR's before they wear, each arm has its own network, and the goals are judged as written."""

from typing import Any

import numpy as np
import pytest
import torch

from robot import ageing_everyday as el
from robot import informed as tl
from robot import repeated as tr
from robot import retrained as wr
from robot import simulated
from robot import unworn as nw
from robot.checkpoint import read_trials


@pytest.mark.sim
def test_a_practice_robot_is_the_same_one_before_it_wears() -> None:
    torque, seed = simulated.quiet_torques("g1"), 229_000_001
    (old, *_), (new, loss, friction) = tl.practised("g1", seed, torque), tl.practised("g1", seed, torque, worn=False)
    assert {k: v for k, v in new.items() if k != "faults"} == {k: v for k, v in old.items() if k != "faults"}
    pairs = list(zip(new["faults"], old["faults"], strict=True))
    assert any(a != b for a, b in pairs) and all(a["level"] >= b["level"] for a, b in pairs if a["kind"] == "strength") and all(a["friction_nm"] <= b["friction_nm"] for a, b in pairs if a["kind"] == "friction")
    rng = np.random.default_rng([seed, 2])
    body = tl.ag.life(rng, "g1", torque, seed)
    rng.uniform()
    assert new["faults"] == wr.at_home(tl.ag.aged(body, 0.0, torque, rng))["faults"]
    errors = tl.mistakes("g1")[1][el.CHECKS[0]]
    assert np.abs(errors - np.r_[loss, friction / torque]).max(1).min() < 1e-12


@pytest.mark.sim
def test_the_practice_episodes_are_those_of_unworn_robots(monkeypatch: pytest.MonkeyPatch) -> None:
    met: list[Any] = []
    practised, torque = tl.practised, simulated.quiet_torques("g1")
    monkeypatch.setattr(tl, "practised", lambda *a: met.append(practised(*a)) or met[-1])
    brain = tl.widened(wr.shipped("g1")[0], 12), wr.shipped("g1")[1]
    try:
        for worn in (True, False):
            tl.tried(("g1", brain, None, [229_000_001], torque), False, worn)
    finally:
        tl.use("g1", None)
    assert [x[0]["faults"] for x in met] == [practised("g1", 229_000_001, torque, worn)[0]["faults"] for worn in (True, False)] and met[0][0] != met[1][0]


def test_only_the_wear_differs_from_the_second_training(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(wr, "train", lambda *a: seen.append(a))
    monkeypatch.setattr(tr, "tested", lambda *a: seen.append(a))
    for function in ("write_trials", "write_json", "analysed"):
        monkeypatch.setattr(nw, function, lambda *_: None)
    torque = simulated.quiet_torques("g1")
    tr.trained(torque, 1)
    nw.run(1)
    second, unworn, tested = seen
    assert tested[:2] == ("unworn", nw.BASE) and tested[3] is nw.networks
    assert unworn[:4] == second[:4] and unworn[6] == second[6] and unworn[9:] == second[9:]
    assert np.array_equal(unworn[4].weights(), second[4].weights()) and torch.equal(unworn[4].critic[0].weight, second[4].critic[0].weight)
    assert unworn[5].func is second[5].func is tl.tried and (second[5].keywords, unworn[5].keywords) == ({"informed": False, "worn": True}, {"informed": False, "worn": False})
    assert unworn[7] != second[7] and unworn[8] == second[8] | {"worn": False}


def test_each_arm_walks_with_its_own_network_on_new_robots() -> None:
    fresh, second = np.ones(3, np.float32), read_trials(tr.TRIALS)
    minds = nw.networks(fresh, 0.5)
    assert tuple(minds) == (*tr.ARMS, "unworn") and minds["unworn"] == (fresh, 0.5)
    kept = minds["second"]
    assert kept is not None and np.array_equal(kept[0], np.array(second["brain"]["weights"], np.float32)) and kept[1] == second["gyro"]
    assert len({nw.BASE, tr.BASE, tr.PRACTICE, tl.BASE, tl.PRACTICE}) == 5


@pytest.mark.parametrize(("new", "worn", "missed", "same"), [
    ((12, 6, 6, 6), (20, 7, 7, 14), set(), False), ((12, 6, 6, 6), (20, 7, 7, 7), {"nw2", "nw3"}, True), ((12, 6, 6, 13), (20, 7, 7, 14), {"nw3"}, False),
    ((12, 6, 6, 6), (20, 7, 14, 14), {"nw2"}, False), ((12, 6, 6, 6), (20, 14, 7, 14), {"nw2"}, False), ((12, 6, 6, 6), (20, 7, 7, 20), {"nw1"}, False),
    ((12, 6, 6, 6), (20, 14, 14, 7), {"nw2", "nw3"}, False),
])
def test_the_goals_are_met_and_missed_as_written(new: tuple[int, ...], worn: tuple[int, ...], missed: set[str], same: bool) -> None:
    fell = {arm: [[[int(i < (b if age else a)) for i in range(20)] for age in range(4)]] * 10 for arm, a, b in zip((*tr.ARMS, "unworn"), new, worn, strict=True)}
    out = nw.analysed({"falls": fell, "walks": [{"fell": 0, "error": 0.1}], "brain": {"iteration": 0, "history": []}})
    assert {k for k, met in out["verdicts"].items() if not met} == missed and out["no_difference"] == same
