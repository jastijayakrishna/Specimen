"""Tests of the lever sweep. Run from the repo root with python -m pytest -q."""

import numpy as np
import pytest

from robot.core import branch, steps
from robot.recovery.branch import alarm_state as stage_a
from robot.recovery.levers import EARLY, LEVERS, alarm_state
from robot.recovery.run import stage2_alarm
from robot.walker import CTRL_HZ, Episode, Walker, episode, fallen


def test_each_lever_is_what_the_notes_say() -> None:
    cmd, v = np.array([0.6, 0.1, 0.2], dtype=np.float32), np.array([1.4, -0.3, 0.05])
    held = {name: (command(cmd, v), tempo, stiffness, crouch, hold) for name, (command, tempo, stiffness, crouch, hold) in LEVERS.items()}
    assert list(held)[0] == "carry_on" and set(EARLY) <= set(held)
    for name, command, rest in (
        ("carry_on", cmd, (10, 1.0, 0.0, 50)),
        ("stop", [0, 0, 0], (10, 1.0, 0.0, 50)),
        ("with_it", [1, -0.3, 0], (10, 1.0, 0.0, 50)),
        ("with_it_half", [0.7, -0.15, 0], (10, 1.0, 0.0, 50)),
        ("against_half", [-0.7, 0.15, 0], (10, 1.0, 0.0, 50)),
        ("with_it_to_2", [1.4, -0.3, 0], (10, 1.0, 0.0, 50)),
        ("with_it_half_s", [1, -0.3, 0], (10, 1.0, 0.0, 25)),
        ("with_it_2_s", [1, -0.3, 0], (10, 1.0, 0.0, 100)),
        ("quick_steps", cmd, (15, 1.0, 0.0, 50)),
        ("slow_steps", cmd, (5, 1.0, 0.0, 50)),
        ("with_it_quick", [1, -0.3, 0], (15, 1.0, 0.0, 50)),
        ("with_it_quicker", [1, -0.3, 0], (20, 1.0, 0.0, 50)),
        ("stiff", cmd, (10, 1.5, 0.0, 50)),
        ("with_it_stiff", [1, -0.3, 0], (10, 1.5, 0.0, 50)),
        ("crouch", cmd, (10, 1.0, 1.0, 50)),
        ("with_it_crouch", [1, -0.3, 0], (10, 1.0, 1.0, 50)),
    ):
        np.testing.assert_allclose(held[name][0], command, rtol=1e-6)
        assert held[name][1:] == rest and held[name][0].dtype == np.float32
    dummies = [held[f"dummy_{k}"] for k in range(3)]
    np.testing.assert_allclose([d[0] - cmd for d in dummies], 1e-3 * np.eye(3), atol=1e-7)       # a thousandth along one axis each
    assert all(d[1:] == (10, 1.0, 0.0, 50) for d in dummies)
    assert len(held) == 19


@pytest.mark.sim
def test_a_branch_holds_its_lever_then_lets_go_and_leaves_the_run_where_it_was() -> None:
    walker = Walker()
    original = episode(walker, 0, "push", 2.0)                  # this run falls
    start = original["mishap_row"] + 5
    fall = fallen(original["height"], original["tilt"])[start:start + 5 * CTRL_HZ]
    run = Episode(walker, 0, "push", 2.0)
    for _ in range(start):
        run.step()
    cmd, v, seen, step = walker.cmd, walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3], [], run.step

    def spy(**kwargs):
        seen.append((walker.cmd.copy(), walker.tempo, walker.stiffness, walker.crouch))
        return step(**kwargs)

    run.step, names = spy, ("carry_on", "with_it_half_s", "with_it_quick", "with_it_crouch")  # type: ignore[method-assign]
    fall_s = branch(run, [LEVERS[name] for name in names], v)
    run.step = step  # type: ignore[method-assign]
    assert fall.any() and fall_s[0] == (fall.argmax() + 1) / CTRL_HZ
    lengths = np.where(np.isnan(fall_s), 5 * CTRL_HZ, fall_s * CTRL_HZ).round().astype(int)
    assert len(seen) == lengths.sum() and lengths[1] > 25       # the half-second lever is seen being let go
    for name, rows in zip(names, np.split(np.arange(len(seen)), lengths.cumsum()[:-1]), strict=True):
        command, *rest, hold = LEVERS[name]
        for n, i in enumerate(rows):
            want = (command(cmd, v), *rest) if n < hold else (cmd, 10, 1.0, 0.0)
            assert np.array_equal(seen[i][0], want[0]) and seen[i][1:] == tuple(want[1:])
    felt, seen[:] = walker.felt_v, []
    run.step = spy  # type: ignore[method-assign]
    branch(run, [LEVERS["with_it"]], felt)                            # the lever reads the velocity it is given: here the one the legs feel
    run.step = step  # type: ignore[method-assign]
    assert np.array_equal(seen[0][0], LEVERS["with_it"][0](cmd, felt)) and not np.array_equal(felt, v) and np.abs(felt - v)[:2].max() < 0.5
    again = [run.step() for _ in range(start, len(original["q"]))]
    assert all(np.array_equal([r[k] for r in again], original[k][start:]) for k in again[0])


@pytest.mark.sim
def test_an_alarm_on_the_row_of_an_early_start_gives_stage_a_s_outcomes() -> None:
    walker, (expected, threshold) = Walker(), stage2_alarm()
    new = alarm_state(walker, 2289, "slip", 0.05, expected, threshold)         # the alarm comes 0.1 s after the floor turns slippery
    old = stage_a(walker, 2289, "slip", 0.05, expected, threshold)
    assert new is not None and old is not None
    assert new["alarm_row"] == old["alarm_row"] == new["mishap_row"] + 4 and new["early_reached"].all()
    assert np.array_equal(new["fall_s"][[0, list(LEVERS).index("stop"), list(LEVERS).index("with_it")]], old["fall_s"][:3], equal_nan=True)


@pytest.mark.sim
@pytest.mark.parametrize("body", ["g1", "h1"])
def test_fast_branches_match_full_sensing_and_restore_noisy_walk(body: str) -> None:
    walker = Walker(body, noise=1)
    run = Episode(walker, 901, "push", 2.0)
    row: dict = {}
    for _ in range(run.at + 2):
        row = run.step()
    saved, cmd, felt = run.save(), walker.cmd, row["felt_v"]
    original_next = run.step()
    choices = [LEVERS[name] for name in ("carry_on", "with_it_quick", "with_it_stiff")]
    reference = []
    for choice in choices:
        run.load(saved)
        reference.append(
            next(((i + 1) / CTRL_HZ for i, r in enumerate(steps(run, choice, felt, cmd, 500)) if fallen(r["height"], r["tilt"], walker.fall_height)), np.nan)
        )
    run.load(saved)
    np.testing.assert_equal(branch(run, choices, felt, 500), reference)
    assert run.row == saved[0]
    for actual, previous in zip(walker.save()[:-1], saved[1][:-1], strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(previous))
    assert walker.save()[-1] == saved[1][-1]
    restored_next = run.step()
    for key in original_next:
        np.testing.assert_array_equal(restored_next[key], original_next[key])
