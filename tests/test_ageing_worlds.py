"""Stage AH's worlds: the bad joint is one joint, and a joint that runs hot wears faster."""

from typing import Any

import numpy as np
import pytest

from robot import ageing as ag
from robot import ageing_worlds as aw


def test_only_one_joint_wears_in_the_bad_joint_world() -> None:
    wear = aw.life(np.random.default_rng(0), "g1", [5.0] * 12, 0, "one bad joint")["wear"]
    assert [np.count_nonzero(wear[k]) for k in ("strength", "friction", "play")] == [1, 1, 0]
    assert np.argmax(wear["strength"]) == np.argmax(wear["friction"])


@pytest.mark.parametrize("world, last", [("mixed", 1.0), ("heat", 1.75)])
def test_a_joint_twice_as_hot_wears_twice_as_fast(world: str, last: float, monkeypatch: pytest.MonkeyPatch) -> None:
    def felt(robot: str, condition: Any, correction: Any, seeds: list[int], torque: list[float]) -> dict[str, Any]:
        hot = 1.0 if len(seeds) == ag.FIRST else 2.0
        return {"fell": 0, "heat": np.array([hot, 1.0])} | {k: np.zeros((1, 2)) for k in ("missing", "asked", "way")} | {"free": np.zeros((1, 2), bool)}

    monkeypatch.setattr(ag, "felt", felt)
    body = {"unit": {"faults": []}, "wear": {"strength": [0.1, 0.1], "friction": [0.5, 0.5], "play": [0.0, 0.0]}}
    lives = aw.lived(("g1", 0, body, [5.0, 5.0], world, 0, {"self": 1.0, "never": None}))
    assert np.allclose(lives["never"][-1]["dose"], [last, 1.0])


def test_the_cap_limits_the_lost_strength_that_is_corrected_but_not_the_friction() -> None:
    z = ag.Correction((0.9, 0.2), (3.0, 1.0))
    assert aw.asked(z, 0.5) == ag.Correction((0.5, 0.2), (3.0, 1.0)) and aw.asked(z, None) is None
