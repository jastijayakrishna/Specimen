"""Headless smoke tests covering all live viewer variations in `robot/recovery/watch.py`."""

import pytest

from robot.recovery.watch import watch_episode


@pytest.mark.sim
def test_watch_episode_headless_push_force_and_quiet() -> None:
    res_push = watch_episode(robot="g1", seed=90000, mishap="push", trigger="velocity", action="self_found_0", seconds=10.0, headless=True)
    assert res_push["alarm_step"] == 285
    assert res_push["fall_step"] is None
    assert res_push["recovery_steps"] >= 14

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
        trigger="gyro",
        action="self_found_0",
        seconds=10.0,
        headless=True,
    )
    assert res_force["alarm_step"] is not None

    res_quiet = watch_episode(robot="g1", seed=90000, mishap="quiet", trigger="none", seconds=2.0, headless=True)
    assert res_quiet["fall_step"] is None


@pytest.mark.sim
def test_the_viewer_shows_the_published_stage_p_trial() -> None:
    from robot.checkpoint import read_json
    from robot.recovery.new_moves import OUT

    trial = read_json(OUT)["h1"]["test"]["rows"][0]
    shown = {
        arm: watch_episode(robot="h1", seed=trial["seed"], mishap="force", strength=1.5, noise=1.0, estimated_contact=True, trigger="gyro", action=arm, headless=True)
        for arm in ("realistic_0", "learned")
    }
    assert all(s["alarm_step"] == trial["alarm"] for s in shown.values())
    assert (shown["realistic_0"]["fall_step"] is not None, shown["learned"]["fall_step"] is not None) == (trial["knob"], trial["learned"])
