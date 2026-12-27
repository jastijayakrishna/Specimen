"""The walker trained on worn robots: its copy is Unitree's network, its episodes are Stage AG's, and PPO's sums are right."""

from pathlib import Path

import numpy as np
import pytest
import torch

from robot import ageing as ag
from robot import retrained as wr
from robot import simulated


def test_advantages_are_what_was_paid_beyond_what_was_expected() -> None:
    paid, value = np.array([0.1, 0.2, 1.0], np.float32), np.array([0.5, 0.4, 0.3], np.float32)
    last = 1.0 - 0.3
    middle = 0.2 + 0.3 - 0.4 + wr.LAMBDA * last
    assert wr.advantages(paid, value) == pytest.approx([0.1 + 0.4 - 0.5 + wr.LAMBDA * middle, middle, last])


def test_a_walker_that_falls_in_quiet_walking_gets_no_alarm_threshold() -> None:
    walks = [{"fell": 0, "peak": float(k)} for k in range(56)]
    assert wr.calibrated(walks + [{"fell": 1, "peak": 1e9}] * 3) == 55
    with pytest.raises(ValueError, match="quiet walking"):
        wr.calibrated(walks + [{"fell": 1, "peak": 1e9}] * 4)


@pytest.mark.sim
def test_training_does_not_go_on_from_other_settings(tmp_path: Path) -> None:
    torch.save({"plan": {"ppo": "other"}}, tmp_path / "retrained-g1.pt")
    with pytest.raises(ValueError, match="other settings"):
        wr.train("g1", simulated.quiet_torques("g1"), 1, tmp_path, wr.Learner(wr.shipped("g1")[0], 47, 12, 33), wr.tried, 0, "retrained", {})


@pytest.mark.sim
def test_an_unchanged_walker_falls_as_in_stage_ag_and_its_copy_acts_alike() -> None:
    torque, brain, seed = simulated.quiet_torques("g1"), wr.shipped("g1"), 229_000_001
    (score, fell), = wr.tried(("g1", brain, None, [seed], torque))
    seen, = wr.tried(("g1", brain, np.zeros(12), [seed], torque))
    assert seen["score"] == score and seen["fell"] == fell
    assert ag.pushed(("g1", wr.practised("g1", seed, torque), None, True, seed))[0] == fell
    with torch.no_grad():
        copy = wr.Net(brain[0], 47, 12)(torch.from_numpy(wr.cut(seen["obs"])).transpose(0, 1), torch.from_numpy(seen["memory"]))
    assert copy.transpose(0, 1).reshape(-1, 12)[: len(seen["obs"])].numpy() == pytest.approx(seen["mean"], abs=1e-4)
