"""Tests of stage H, sideways pushes. Run from the repo root with python -m pytest -q."""

from types import SimpleNamespace

import numpy as np

from robot.core import steps
from robot.recovery.sideways import CANDIDATES, LEVERS, rules, sideways


def test_each_candidate_is_the_proven_lever_with_the_one_change_the_notes_give_it() -> None:
    cmd, v = np.array([0.6, 0.1, 0.2], dtype=np.float32), np.array([0.4, -1.6, 0.05])       # pushed mostly to its right
    half, full = [0.2, -0.8, 0], [0.2, -1, 0]                # half the felt velocity; the sideways part in full, clipped at 1 as every command is
    assert list(LEVERS) == ["carry_on", "dummy_0", "baseline", *CANDIDATES] and len(CANDIDATES) == 7
    for name, command, rest in (
        ("baseline", half, (10, 1.5, 0.0, 50)),
        ("quick", half, (15, 1.5, 0.0, 50)),
        ("quicker", half, (20, 1.5, 0.0, 50)),
        ("held_2_s", half, (10, 1.5, 0.0, 100)),
        ("eased", half, (10, 1.5, 0.0, 50, 25)),
        ("sideways_full", full, (10, 1.5, 0.0, 50)),
        ("sideways_full_quick", full, (15, 1.5, 0.0, 50)),
        ("sideways_full_quick_plain", full, (15, 1.0, 0.0, 50)),
    ):
        np.testing.assert_allclose(LEVERS[name][0](cmd, v), command, rtol=1e-6)
        assert LEVERS[name][1:] == rest and LEVERS[name][0](cmd, v).dtype == np.float32


def test_an_eased_lever_returns_to_normal_in_a_straight_line_over_half_a_second_and_the_others_in_one_step() -> None:
    cmd, v, seen = np.array([0.6, 0.1, 0.2], dtype=np.float32), np.array([1.4, -0.3, 0.05]), []
    walker = SimpleNamespace()
    run = SimpleNamespace(walker=walker, step=lambda **_: seen.append((walker.cmd, walker.tempo, walker.stiffness, walker.crouch)))
    for name in ("baseline", "eased", "quick"):
        seen.clear()
        rows = sum(1 for _ in steps(run, LEVERS[name], v, cmd))
        command, tempo, stiffness, *_ = LEVERS[name]
        assert rows == len(seen) == 250                                         # 5 s
        assert all(np.array_equal(s[0], command(cmd, v)) and s[1:] == (tempo, stiffness, 0.0) for s in seen[:50])        # held for 1 s
        assert all(s[0] is cmd and s[1:] == (10, 1.0, 0.0) for s in seen[74 if name == "eased" else 50:])       # then exactly the run's own command, clock and torques
        if name == "eased":
            np.testing.assert_allclose([s[2] for s in seen[50:75]], 1 + 0.5 * (1 - np.arange(1, 26) / 25))      # the torque factor, 1.5 down to 1
            np.testing.assert_allclose(seen[62][0], cmd + 12 / 25 * (command(cmd, v) - cmd), rtol=1e-6)            # the command, part of the way back
            assert seen[62][0].dtype == np.float32 and seen[62][1] == 10


def test_a_state_is_sideways_when_the_felt_velocity_changed_more_sideways_than_forward_over_one_gait_cycle() -> None:
    x = np.zeros((4, 57))
    x[:, 54:56] = [1.0, 0.2], [0.3, -1.2], [-0.9, 1.0], [-1.0, -1.0]            # the change: forward, to its left
    assert sideways(x).tolist() == [False, True, True, False]


def test_the_two_class_rule_takes_a_candidate_only_in_the_class_where_it_is_proven_to_beat_the_baseline() -> None:
    rng = np.random.default_rng(0)
    side, baseline = rng.random(600) < 0.5, rng.random(600) < 0.5
    helps_sideways = baseline & ~(side & (rng.random(600) < 0.6))               # saves 6 in 10 of the baseline's sideways falls, changes nothing else
    luck = baseline ^ (rng.random(600) < 0.15)
    one, by_class = rules(np.stack([baseline, luck, helps_sideways], axis=1), side, rng)
    assert one == 2 and by_class == {False: 0, True: 2}
    assert rules(np.stack([baseline, luck, luck], axis=1), side, rng) == (0, {False: 0, True: 0})
