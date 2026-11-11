import numpy as np
import pytest

from experiments.step2_recover.fixes import FIXES
from experiments.step2_recover.recover import Recover


class Chunks:
    """An inner policy that answers with three numbered actions and remembers what it was shown."""

    def reset(self, seed):
        self.seen = []

    def __call__(self, obs):
        self.seen.append(obs)
        return np.arange(3.0)[:, None] + 10 * len(self.seen)


class AlarmAt:
    def __init__(self, call):
        self.call = call

    def reset(self, seed):
        self.calls = 0

    def check(self, rec):
        self.calls += 1
        return (42, "drop") if self.calls == self.call else None


def test_one_fix_is_played_to_its_end_then_the_policy_starts_afresh_and_the_monitor_is_not_asked_again(monkeypatch):
    monkeypatch.setitem(FIXES, "two steps", lambda rec, model: iter(np.array([[-1.0], [-2.0]])))
    inner, monitor, asked = Chunks(), AlarmAt(2), []
    policy = Recover(inner, monitor, lambda row, name: asked.append(name) or "two steps", None, None)
    policy.reset(0)
    played = [policy(obs) for obs in "abcdefg"]
    assert all(a.shape == (1, 1) for a in played)
    assert [a.item() for a in played] == [10, -1, -2, 20, 21, 22, 30]    # 11 and 12 were dropped
    assert inner.seen == ["a", "d", "g"] and asked == ["drop"] and monitor.calls == 2
    assert policy.log() == {"alarm_row": 42, "alarm_name": "drop", "fix": "two steps", "fix_steps": 2}


def test_carry_on_plays_nothing_and_the_policy_goes_on_from_what_it_sees_now():
    inner = Chunks()
    policy = Recover(inner, AlarmAt(2), lambda row, name: "carry on", None, None)
    policy.reset(0)
    assert [policy(obs).item() for obs in "abc"] == [10, 20, 21] and inner.seen == ["a", "b"]
    assert policy.log() == {"alarm_row": 42, "alarm_name": "drop", "fix": "carry on", "fix_steps": 0}


def test_without_an_alarm_the_log_is_empty():
    policy = Recover(Chunks(), AlarmAt(0), None, None, None)
    policy.reset(0)
    policy("a")
    assert policy.log() == {"alarm_row": -1, "alarm_name": "", "fix": "", "fix_steps": 0}


@pytest.mark.sim
def test_with_a_monitor_that_never_alarms_the_wrapped_run_is_the_plain_run():
    from catch.world import seed
    from experiments.step2_recover import run
    env, rec, policy = run.setup("PickCube-v1")
    plain = run.episode(env, rec, policy, "PickCube-v1", "bump", 4)
    wrapped = run.episode(env, rec, policy, "PickCube-v1", "bump", 4, AlarmAt(0), None)
    env.close()
    assert int(plain["seed"]) == seed("practice", "PickCube-v1", 1004) and bool(plain["mishap_applied"])
    assert int(wrapped["alarm_row"]) == -1
    for key in plain:
        assert np.array_equal(plain[key], wrapped[key]), key
