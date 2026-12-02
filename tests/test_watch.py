"""Headless smoke tests covering all live viewer variations in `robot/watch.py`."""

import pytest

from robot.watch import watch_episode


@pytest.mark.sim
def test_watch_episode_headless_push_force_and_capture() -> None:
    res_push = watch_episode(robot="g1", seed=90000, mishap="push", trigger="velocity", action="self_found_0", seconds=10.0, headless=True)
    assert res_push["alarm_step"] == 285
    assert res_push["fall_step"] is None
    assert res_push["recovery_steps"] >= 14

    res_brake = watch_episode(robot="g1", seed=90000, mishap="push", trigger="velocity", action="settled_brake", seconds=10.0, headless=True)
    assert res_brake["alarm_step"] == 285
    assert res_brake["fall_step"] is None
    assert 2 <= res_brake["recovery_steps"] <= 6
    assert res_brake["recovery_dist_m"] < res_push["recovery_dist_m"]

    res_carry = watch_episode(robot="g1", seed=90000, mishap="push", trigger="velocity", action="carry_on", seconds=7.5, headless=True)
    assert res_carry["fall_step"] is not None

    res_force = watch_episode(
        robot="g1",
        seed=410015,
        mishap="force",
        strength=1.25,
        speed=0.8,
        noise=1.0,
        estimated_contact=True,
        trigger="fused",
        action="lateral_capture_ema",
        seconds=10.0,
        headless=True,
    )
    assert res_force["alarm_step"] is not None

    res_quiet = watch_episode(robot="g1", seed=90000, mishap="quiet", trigger="none", seconds=2.0, headless=True)
    assert res_quiet["fall_step"] is None
