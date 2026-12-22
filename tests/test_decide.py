"""Tests of the decision rules of stage D. Run from the repo root with python -m pytest -q."""

import numpy as np
import pytest

from robot.recovery.decide import gate, proven_lever


def states(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    """Carry on falls in half the states. Lever 1 saves every state where its predicted gain is above 0.2 and fells every other."""
    rng = np.random.default_rng(seed)
    gain = rng.uniform(-0.5, 0.5, n)
    return np.stack([np.full(n, 0.5), 0.5 + gain], axis=1), np.stack([rng.random(n) < 0.5, gain <= 0.2], axis=1), rng


def test_the_gate_picks_the_margin_with_the_most_proven_gain_and_none_when_no_gain_is_proven() -> None:
    value, fell, rng = states()
    assert gate(value, fell, rng) == 0.2
    fell[:, 1] = np.random.default_rng(1).random(len(fell)) < 0.5       # a lever that changes outcomes by luck alone
    assert gate(value, fell, rng) is None


def test_a_lever_is_proven_when_it_prevents_more_falls_than_it_causes_beyond_chance() -> None:
    rng = np.random.default_rng(0)
    carry = rng.random(400) < 0.5
    saves_some, luck, harms = carry & (rng.random(400) < 0.7), rng.random(400) < 0.5, carry | (rng.random(400) < 0.3)
    assert proven_lever(np.stack([carry, luck, saves_some, harms], axis=1), rng) == 2
    assert proven_lever(np.stack([carry, luck, harms], axis=1), rng) == 0          # nothing proven: carry on


@pytest.mark.slow
def test_levers_and_margins_that_change_outcomes_by_luck_alone_are_seldom_called_proven() -> None:
    rng, wrong = np.random.default_rng(0), 0
    for _ in range(60):
        carry = rng.random(400) < 0.5
        fell = np.stack([carry] + [carry ^ (rng.random(400) < 0.15) for _ in range(7)], axis=1)       # seven levers that each flip 15% of the outcomes
        wrong += (proven_lever(fell, rng) != 0) + (gate(rng.random((400, 8)), fell, rng) is not None)
    assert wrong <= 6                                                   # 120 chances, each allowed 5%
