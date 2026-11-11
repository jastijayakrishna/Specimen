"""Tests of the decision rules on hand-built cases. Run from the repo root: .venv/Scripts/python.exe -I -m pytest experiments/step7_humanoid -q"""
import numpy as np

from learn import choices, compare, hand_rule, margin_for


def test_the_learned_rule_intervenes_only_when_a_correction_beats_carry_on_by_more_than_the_margin():
    #                 carry on, stop, go with it, turn into it
    value = np.array([[0.5, 0.6, 0.9, 0.2],
                      [0.5, 0.52, 0.4, 0.3],
                      [0.9, 0.1, 0.1, 0.1]])
    assert choices(value, margin=0.1).tolist() == [2, 0, 0]
    assert choices(value, margin=0.0).tolist() == [2, 1, 0]


def test_the_margin_is_the_smallest_that_keeps_choices_worse_than_carry_on_to_5_percent():
    value = np.array([[0.5, 0.68, 0, 0]] + [[0.2, 0.9, 0, 0]] * 9)       # stop looks better everywhere
    fell = np.array([[False, True, True, True]] + [[True, False, True, True]] * 9)      # but in the first state it causes the fall
    assert np.isclose(margin_for(value, fell), 0.2)                      # 0.15 still lets the harmful choice through: 1 of 10 is over 5%
    assert margin_for(value[1:], fell[1:]) == 0


def test_the_hand_rule_takes_the_correction_with_fewest_falls_and_the_tilt_threshold_with_fewest_falls():
    tilt = np.array([0.05, 0.1, 0.3, 0.4])
    fell = np.array([[False, True, True, True],
                     [False, True, True, True],
                     [True, True, False, True],
                     [True, True, False, False]])
    assert hand_rule(tilt, fell) == (2, 0.1)                             # go with it, above the tilt of the last run it would spoil


def test_the_comparison_counts_falls_prevented_and_caused_and_tests_them_exactly():
    ours, theirs = np.array([True, False, False, False, True]), np.array([True, True, True, False, False])
    out = compare(ours, theirs, np.random.default_rng(0))
    assert (out["falls_prevented"], out["falls_caused"]) == (2, 1) and np.isclose(out["difference_in_fall_rate"], -0.2)
    assert out["mcnemar_p"] == 1.0 and out["ci95"][0] <= -0.2 <= out["ci95"][1]
