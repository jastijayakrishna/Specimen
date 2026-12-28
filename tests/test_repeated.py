"""Stage TR: the second training starts elsewhere than the first, from the same walker, and the goals are judged as written."""

from typing import Any

import numpy as np
import pytest
import torch

from robot import informed as tl
from robot import repeated as tr
from robot import retrained as wr


def test_another_seed_starts_another_critic_and_the_same_walker(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(wr, "train", lambda *a: seen.append(a))
    tl.trained("g1", False, [1.0] * 12, 1)
    tr.trained([1.0] * 12, 1)
    (first, second), (a, b) = seen, (x[4] for x in seen)
    assert np.array_equal(a.weights(), b.weights()) and not torch.equal(a.critic[0].weight, b.critic[0].weight)
    assert second[6] - first[6] == 20_000_000 and second[7] != first[7] and second[8] == first[8] | {"seed": 1} and second[9:] == first[9:]
    assert second[5].func is first[5].func and second[5].keywords == first[5].keywords


@pytest.mark.parametrize(("change", "missed"), [({}, set()), ({"second": 10}, {"tr1"}), ({"first": 10}, {"tr2"}), ({"new": 2}, {"tr3"}), ({"new": 1}, set())])
def test_the_goals_are_met_and_missed_as_written(change: dict[str, int], missed: set[str]) -> None:
    worn = {"today": 10, "first": 6, "second": 6} | {k: v for k, v in change.items() if k in tr.ARMS}
    fell = {arm: [[[int(i < (worn[arm] if age else change.get("new", 0) if arm == "second" else 0)) for i in range(20)] for age in range(4)]] * 10 for arm in tr.ARMS}
    out = tr.analysed({"falls": fell, "walks": [{"fell": 0, "error": 0.1}], "brain": {"iteration": 0, "history": []}})
    assert {k for k, met in out["verdicts"].items() if not met} == missed
