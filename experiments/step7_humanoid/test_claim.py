"""Tests of the Stage J decisions that do not need a finished simulation. Run from the repo root."""
import numpy as np

from claim import OFF, Residual, ablate, adopted_mean, blind_row, fit_threshold, fisher_fewer, replay, threshold_matching
from self_found import KNOBS


def test_one_knob_goes_back_to_off_and_the_other_five_stay():
    knobs = np.array([0.5, 0.4, 2.0, 1.5, 2.0, 0.5])
    for name, off in OFF.items():
        out = ablate(knobs, name)
        assert out[KNOBS.index(name)] == off
        kept = [i for i in range(6) if i != KNOBS.index(name)]
        np.testing.assert_array_equal(out[kept], knobs[kept])


def test_the_gyro_threshold_matches_the_velocity_alarms_count_and_prefers_the_higher_threshold():
    threshold, hits = threshold_matching(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 2)
    assert hits == 2 and threshold == 3.0
    threshold, hits = threshold_matching(np.array([1.0, 1.0, 1.0]), 0)
    assert hits == 0 and threshold > 1
    threshold, hits = threshold_matching(np.array([1.0, 2.0, 2.0, 4.0]), 2)
    assert (threshold, hits) == (2.0, 1)                       # one alarm and three alarms are equally far from two; the smaller count wins


def test_a_blind_alarm_is_fixed_by_the_seed_and_fires_at_the_given_rate():
    when = [10, 20, 30]
    assert blind_row(3, 0.0, when) == -1 and blind_row(3, 1.0, []) == -1
    rows = [blind_row(seed, 1.0, when) for seed in range(40)]
    assert set(rows) <= set(when) and len(set(rows)) > 1
    fired = [blind_row(seed, 0.25, when) for seed in range(400)]
    assert 70 < sum(row >= 0 for row in fired) < 130
    assert blind_row(5, 0.25, when) == blind_row(5, 0.25, when)


def test_the_contact_threshold_separates_a_loaded_foot_from_an_unloaded_one():
    torque = np.array([0.1, 0.2, 5.0, 6.0, 0.1, 7.0])
    down = np.array([0, 0, 1, 1, 0, 1], dtype=bool)
    threshold, accuracy = fit_threshold(torque, down)
    assert accuracy == 1 and 0.2 < threshold <= 5


def test_a_rewarded_sample_moves_the_mean_toward_itself_and_confirmation_does_not_adopt_a_tie():
    policy = Residual(lr=0.5, sigma=1.0)
    x = np.zeros(policy.w.shape[1])
    _, sample, z = policy.sample(x, np.random.default_rng(0))
    before = policy.mean.copy()
    policy.update(x, sample, z, 1.0)
    assert np.dot(policy.mean - before, sample - z) > 0
    rows = np.zeros((4, 18 + policy.w.shape[1]))
    rows[:, 0] = [10, 11, 12, 13]                 # even seeds are the mean action
    rows[:, 2] = 1
    rows[:, 3] = 100
    rows[:, 4] = [np.nan, np.nan, 0.2, 0.2]        # each rule stays up once and falls once
    assert not adopted_mean(rows)
    rows = np.zeros((40, rows.shape[1]))
    rows[:, 0] = np.arange(40)
    rows[:, 2] = 1
    rows[:, 3] = 100
    rows[:, 4] = np.where(np.arange(40) % 2 == 0, np.nan, 0.2)   # the mean action stays up on all 20; doing nothing falls on all 20
    assert adopted_mean(rows)
    assert fisher_fewer(18, 20, 10, 20) < 0.05


def test_replaying_saved_tries_repeats_the_update():
    policy = Residual()
    x = np.linspace(-1, 1, policy.w.shape[1])
    knobs, sample, z = policy.sample(x, np.random.default_rng(4))
    policy.update(x, sample, z, 1.0)
    row = np.concatenate([[1, 1.5, 0, 80, np.nan, 1], sample, z, x])
    again = replay(row[None, :])
    np.testing.assert_allclose(again.mean, policy.mean)
    np.testing.assert_allclose(again.w, policy.w)
    assert knobs.shape == (6,)
