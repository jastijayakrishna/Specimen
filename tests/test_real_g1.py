"""The real recordings' path to the wear reader: wear added to a recording that fits the model exactly is read back exactly."""

import numpy as np

from robot import ageing as ag
from robot import real_g1 as rg
from robot import real_g1_loads as rl


def test_wear_added_to_a_perfect_recording_is_read_back() -> None:
    t = np.arange(0, 60, 0.005)
    phase = 2 * np.pi * t[:, None] * np.linspace(0.6, 1.4, rg.N)
    speed, needed, torque = 3 * np.sin(phase), 20 * np.cos(0.7 * phase), np.full(rg.N, 10.0)
    at = np.arange(10, len(t) - 10, rg.EVERY)
    clip = {"time": t, "speed": speed, "torque": needed, "width": np.array(0.01), "at": at, "needed": needed[at], "stance": np.arange(len(at)) // 200 % 2}
    new = ag.read(rg.felt(clip, 0.0, torque), None, None)
    loss, friction = np.linspace(0, 0.4, rg.N), np.linspace(1.5, 0, rg.N)
    assert np.allclose(rg.change(clip, 0.0, torque, new), 0, atol=1e-3)
    assert np.allclose(rg.change(clip, 0.0, torque, new, loss, friction), [loss, friction], atol=0.03)
    new = ag.read(rg.felt(clip, 0.0, torque, air=rg.ANKLES), None, None)          # the ankles in the air: friction only
    read = np.array(rg.change(clip, 0.0, torque, new, 0.0, friction, rg.ANKLES))
    assert np.allclose(read[1], friction, atol=0.03) and np.all(read[0][rg.ANKLES] == 0)


def test_a_recording_out_of_step_is_caught() -> None:
    t = np.arange(0, 20, 0.005)
    needed = np.random.default_rng(0).normal(size=(len(t), rg.N)).cumsum(0)
    at = np.arange(20, len(t) - 20)
    for shift, late in ((0, 0.0), (7, 0.035)):
        clip = {"time": t, "torque": np.roll(needed, shift, axis=0), "at": at, "needed": needed[at]}
        assert np.isclose(rg.lag(clip), late) and (rg.lag(clip) > rg.LATE) == (shift == 7)


def test_a_load_added_to_a_real_signal_is_told_from_wear_and_the_first_reading_cancels_the_models_error() -> None:
    rng, t = np.random.default_rng(1), np.arange(0, 160, 0.005)
    phase = 2 * np.pi * t[:, None] * np.linspace(0.6, 1.4, rg.N)
    speed, torque, at = 3 * np.sin(phase), np.full(rg.N, 10.0), np.arange(10, len(t) - 10, rg.EVERY)
    own = rng.normal(size=(rl.KNOWN, 1, rg.N)) + np.array([np.cos(phase[at] * f) for f in (0.31, 0.43, 0.57, 0.73)])
    needed, load = 20 * np.cos(0.7 * phase), np.concatenate([own, np.repeat(own[1:2], len(rl.PLACES), 0)])
    phantom = -6 * load[0]                                                       # the maker's model takes the trunk for 6 kg too heavy
    clip = {"time": t, "speed": speed, "torque": needed, "width": np.array(0.01), "at": at, "needed": needed[at] - phantom, "stance": np.arange(len(at)) // 200 % 2, "load": load}
    loss, friction = np.where(np.isin(np.arange(rg.N), rg.ANKLES), 0, np.linspace(0, 0.3, rg.N)), np.linspace(1, 0, rg.N)
    for reader, right in (("repaired", True), ("everyday", False)):
        new, base = rl.first(reader, [clip], torque)
        quiet = rl.change(reader, rl.felt(clip, 120.0, torque), new, base)
        assert (abs(quiet[2]) < 0.3) == right, reader
        worn = rl.change(reader, rl.felt(clip, 120.0, torque, loss, friction, 3.0, 2), new, base)
        assert (abs(worn[2] - 3) < 0.3) == right, reader
        assert not right or np.allclose(worn[:2], [loss, friction], atol=0.05)
