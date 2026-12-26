"""Stage SC's verdicts say what report/notes.md says, on made-up trials, and every arm gets its own reader and its own correction."""

from typing import Any

import numpy as np
import pytest

from robot import ageing as ag
from robot import ageing_calendar as cal
from robot import ageing_everyday as el
from robot import ageing_motors as am
from robot import ageing_stronger as sc
from robot.ageing_rivals import Stiffer


def trials(joints: int, worst: float = 1.0, **falls: Any) -> dict[str, Any]:
    """Ten robots, twenty pushes: arms fall in `falls` (new, worn) of the first ten pushes; the stronger robot's worst motor is `worst` times the others'."""
    def fell(new: int, worn: int) -> list[Any]:
        return np.repeat((np.arange(20) < np.array([new, worn, worn, worn])[:, None])[None], 10, 0).tolist()

    def life(arm: str) -> list[Any]:
        return [[{"age": age, "fell": 0, "heat": [4.0 * (worst if arm == "stronger" and age == 1.0 else 1.0)] * joints} for age in el.CHECKS]] * 10

    return {"torque": [2.0] * joints, "share": 0.25, "falls": {arm: fell(*falls.get(arm, (0, 20))) for arm in sc.ARMS},
            "lives": {arm: life(arm) for arm in ("repaired", "everyday", "stronger")}}


GOOD: dict[str, Any] = {"stronger": (0, 0)}
EQUAL: dict[str, Any] = {"stronger": (0, 20)}


@pytest.mark.parametrize(("joints", "case", "met"), [
    (12, GOOD, {"sc1": True, "sc3": True, "sc4": True, "sc5": True, "sc6": True}),
    (12, EQUAL, {"sc1": False, "sc3": False, "sc4": True, "sc5": True, "sc6": True}),
    (10, EQUAL, {"sc2": True, "sc3": False, "sc4": True, "sc5": True, "sc6": True}),
    (10, {"stronger": (1, 2), "everyday": (0, 0), "repaired": (0, 0)}, {"sc2": False, "sc3": True, "sc4": True, "sc5": False, "sc6": True}),
    (10, GOOD | {"stronger": (2, 0), "worst": 1.24}, {"sc2": True, "sc3": True, "sc4": False, "sc5": True, "sc6": True}),
    (10, GOOD | {"worst": 1.26}, {"sc2": True, "sc3": True, "sc4": True, "sc5": True, "sc6": False}),
])
def test_the_goals_are_met_and_missed_as_written(joints: int, case: dict[str, Any], met: dict[str, bool]) -> None:
    assert sc.analysed(trials(joints, **case))["verdicts"] == met


def test_the_calendar_goal_is_met_only_by_a_clear_gain() -> None:
    always = trials(12)["falls"]["reflex"]
    rival = {"falls": {"stronger": always, "everyday": always}, "heat": {"stiffer": [[8.0] * 12] * 10}}
    good = cal.analysed(rival, trials(12, **GOOD))
    assert (good["own_minus_average"]["stronger"]["value"], good["hottest_motor"]) == (-1.0, {"stiffer": 2.0})
    assert good["verdicts"] == {"sc7": True, "sc8": False}
    assert cal.analysed(rival, trials(12, everyday=(0, 0)))["verdicts"] == {"sc7": False, "sc8": True}


def test_the_calendar_knows_the_average_of_the_readings_and_no_robot() -> None:
    lives = [[{"age": age, "loss": [x * age, 0.0], "friction": [0.0, x]} for age in (0.0, 0.25)] for x in (1.0, 3.0)]
    assert cal.average(lives) == [{"age": age, "loss": [2 * age, 0.0], "friction": [0.0, 2.0]} for age in (0.0, 0.25)]


def test_each_arm_has_its_own_reader_and_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    body, torque = {"wear": {"strength": [0.1, 0.1], "friction": [0.2, 0.2]}}, [2.0, 2.0]
    life = [{"age": 0.75, "loss": [0.3, 0.0], "friction": [0.4, 0.0]}]
    assert el.told("stiffer", body, [], 1.0, 0.25, torque) == Stiffer(1.5)
    for arm, kind in (("everyday", am.Repaired), ("stronger", am.Stronger)):
        z = el.told(arm, body, life, 1.0, 0.25, torque).correction
        assert type(z) is kind and tuple(z.loss) == (0.3, 0.0)
    used: list[str] = []

    def reader(name: str) -> Any:
        return lambda *_: used.append(name) or {"loss": [0.0, 0.0], "friction": [0.0, 0.0], "offset": [0.0, 0.0]}

    monkeypatch.setattr(ag, "read", reader("old"))
    monkeypatch.setattr(el, "read", reader("new"))
    monkeypatch.setattr(el, "newborn", lambda *_: {})
    monkeypatch.setattr(el, "day", lambda *_: {})
    monkeypatch.setattr(el, "walked", lambda *_: {"fell": 0, "heat": np.zeros(2)})
    for arm, name in (("repaired", "old"), ("everyday", "new"), ("stronger", "new")):
        used.clear()
        el.lived(("g1", 0, 0, body, torque, arm, 0.25))
        assert used == ["old"] + [name] * len(el.CHECKS), arm
