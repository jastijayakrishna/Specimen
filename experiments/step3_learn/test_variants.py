import numpy as np

from experiments.step3_learn.learner import Table
from experiments.step3_learn.variants import A, B, FIXES, PHASE, Fading, Weighted, blamed, disturbances, first_right, practice


def test_a_lesson_fades_at_each_later_decision_under_its_name_fast_in_one_set_of_counts_and_slowly_in_the_other():
    table = Fading(FIXES, (0.9, 0.999))
    table.learn("slip", "home", True)
    assert table.counts["slip"][2, 0] == 2
    for _ in range(50):
        table.learn("slip", "lift", False)
        table.learn("bump", "lift", False)             # another name's decisions fade nothing here
    assert np.isclose(table.counts["slip"][2, 0], 0.9 ** 50 + 0.999 ** 50)


def test_a_fading_table_follows_a_change_that_the_plain_table_is_slow_to_follow():
    plain, fading = Table(FIXES), Fading(FIXES, (0.9,))
    for table in (plain, fading):
        for n in range(230):
            table.learn("slip", "home", n < 200)       # worked 200 times, then failed 30 times
    assert plain.posterior("slip")[0][2] / plain.posterior("slip")[:, 2].sum() > 0.8
    assert fading.posterior("slip")[0][2] / fading.posterior("slip")[:, 2].sum() < 0.2


def test_a_table_that_keeps_everything_is_the_plain_table():
    plain, fading, rng = Table(FIXES), Fading(FIXES, (1.0,)), np.random.default_rng(0)
    for _ in range(40):
        lesson = "slip", FIXES[rng.integers(3)], rng.random() < 0.5
        plain.learn(*lesson)
        fading.learn(*lesson)
    assert (plain.posterior("slip") == fading.posterior("slip")).all() and plain.best("slip") == fading.best("slip")
    assert (fading.posterior("never seen") == 1).all()


def test_a_lesson_counts_for_as_much_as_the_chance_that_the_fix_caused_the_outcome():
    table = Weighted(FIXES)
    table.learn("slip", "lift", True, 0.25)
    table.learn("slip", "lift", False, 1.0)
    table.learn("slip", "home", False, 0.0)
    assert table.posterior("slip").tolist() == [[1, 1.25, 1], [1, 2, 1]]


def test_practice_is_judged_by_the_rates_of_its_own_phase():
    tried, duty = practice(Table(FIXES), (A, B), 0)
    assert len(tried) == len(duty) == 2 * PHASE
    assert tried[0] and not duty[0]                                         # the best fix tried once is not yet the duty choice
    assert tried[PHASE - 50:PHASE].mean() > 0.8 and duty[PHASE - 1]         # "home" is best under A, and found
    assert not tried[PHASE] and not duty[PHASE]                             # the same choice is a mistake one decision later, under B


def test_the_wait_for_the_right_choice_is_counted_from_the_switch_and_a_phase_never_got_right_counts_one_more_than_its_length():
    assert first_right(np.array([False, False, True, False])) == 3
    assert first_right(np.array([False, False, False])) == 4


def test_a_disturbance_decides_the_stated_share_of_outcomes_and_only_where_the_sabotage_was_still_to_come():
    for q in (0.0, 0.1, 0.3):
        left, disturbed = disturbances(q, 200_000, np.random.default_rng(0))
        assert abs(disturbed.mean() - q) < 0.003
        assert (left[disturbed] > 0).all() and ((left >= 0) & (left < 1)).all()
        assert abs((left > 0).mean() - 0.6) < 0.005                         # the robot's cue is there whatever q is


def test_disturbances_drag_the_learned_rates_from_the_truth_and_weights_bring_them_back():
    error = {(q, weighted): np.mean([blamed(q, weighted, seed)[0] for seed in range(30)]) for q in (0.0, 0.3) for weighted in (False, True)}
    assert error[0.3, False] > 1.5 * error[0.0, False]
    assert error[0.3, True] < error[0.3, False]
