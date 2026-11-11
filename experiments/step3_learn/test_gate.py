import numpy as np

from experiments.step3_learn.gate import DELTA, RULES, accepts, afresh, chance, decisions, in_use, losses, negative_flips, refits, replay, saved, score, stream
from experiments.step3_learn.learner import Learner


def test_the_loss_of_one_decision_is_the_log_of_the_chance_given_to_what_happened():
    assert np.allclose(losses(np.array([0.8, 0.8, 0.0]), np.array([True, False, True])), -np.log([0.8, 0.2, 1e-6]))


def test_new_networks_that_are_clearly_better_on_the_protected_memory_are_accepted():
    rng = np.random.default_rng(0)
    old = rng.exponential(0.5, 200)
    assert accepts(old, old - 0.1 + rng.normal(0, 0.1, 200), 0.05)


def test_new_networks_that_look_better_only_by_luck_are_not_accepted():
    rng = np.random.default_rng(0)
    old, gain = rng.exponential(0.5, 50), rng.normal(0, 1, 50)
    new = old - (gain - gain.mean() + 0.05)
    assert new.mean() < old.mean()                     # the rule in learner.py would take them
    assert not accepts(old, new, 0.05)


def test_networks_that_are_truly_no_better_are_accepted_in_at_most_delta_of_the_trials():
    ok = np.random.default_rng(0).random((5000, 100)) < 0.8
    old, new = losses(np.full(ok.shape, 0.665), ok), losses(np.full(ok.shape, 0.905), ok)      # true losses 0.545 and 0.551
    assert np.mean([accepts(a, b, 0.05) for a, b in zip(old, new)]) <= 0.05


def test_splitting_delta_over_the_planned_tests_asks_for_more_evidence():
    rng = np.random.default_rng(0)
    old, gain = rng.exponential(0.5, 200), rng.normal(0, 0.1, 200)
    new = old - (gain - gain.mean() + 0.02)            # 0.02 better, give or take 0.007
    assert accepts(old, new, 0.05) and not accepts(old, new, 0.05, planned=100)


def test_a_negative_flip_is_a_decision_the_old_networks_called_right_and_the_new_call_wrong():
    ok = np.array([True, True, False, False, True])
    old, new = losses(np.array([0.9, 0.9, 0.2, 0.7, 0.4]), ok), losses(np.array([0.6, 0.3, 0.8, 0.1, 0.2]), ok)
    assert negative_flips(old, new) == 2               # the second and third; the fourth is a gain, the fifth was wrong before


class TwoCopies:
    def chances(self, x):
        return np.array([[[0.2, 0.4]], [[0.6, 0.8]]])


def test_the_chance_judged_is_the_average_of_the_copies_for_the_fix_that_was_tried():
    assert np.allclose(chance(TwoCopies(), np.zeros((1, 4)), np.array([1])), [0.6])


def no_higher(old, new):
    return new.mean() <= old.mean()


def test_each_refit_is_judged_on_the_protected_memory_so_far_and_a_rejected_one_changes_nothing():
    memory = np.array([[1.0] * 40, [0.5] * 20 + [9.0] * 20, [5.0] * 40, [5.0] * 40])     # ten protected decisions per refit
    assert in_use(memory, no_higher).tolist() == [0, 1, 1, 1]


def test_an_update_is_scored_against_the_networks_in_use_by_the_truth_of_fresh_decisions():
    memory = np.array([[1.0] * 40, [0.5] * 40, [2.0] * 40, [0.4] * 40])       # the second and fourth refits are taken, the third is not
    truth = np.array([[0.2] * 4, [0.2, 0.2, 0.2, 1.0], [0.1] * 4, [0.1, 0.1, 0.1, 0.8]])       # the second is truly worse; the fourth beats the second, which is in use
    out = score([(memory, truth)], no_higher)
    assert (out["updates_judged"], out["accepted"]) == (3, 2)
    assert (out["accepted_that_are_truly_worse"]["count"], out["truly_worse_that_were_accepted"]["of"]) == (1, 1)
    assert (out["truly_better_that_were_rejected"]["count"], out["truly_better_that_were_rejected"]["of"]) == (1, 2)
    assert out["negative_flips_per_accepted_update"] == 0.125                  # one of four decisions at the second refit; none at the fourth, wrong where the second was
    assert np.isclose(out["true_loss_of_the_networks_in_use"], (0.2 + 0.4 + 0.4 + 0.275) / 4)
    assert out["sequences_with_a_truly_worse_update_accepted"] == 1


def test_on_memories_drawn_afresh_a_bound_is_charged_for_each_truly_worse_predictor_it_accepts():
    ok = np.random.default_rng(0).random(20_000) < 0.8
    truth = np.array([losses(np.full(ok.shape, chance), ok) for chance in (0.8, 0.6)])
    tally = afresh(truth, 400, 300, np.random.default_rng(0))                  # tally[truly worse, accepted]
    assert all(counts.sum() == 300 for counts in tally.values())
    assert tally["t"][1, 1] <= DELTA * tally["t"][1].sum() and tally["t"][0, 1] > 0.9 * tally["t"][0].sum()
    assert tally["Bernstein"][:, 1].sum() == 0                                  # too few decisions for a bound that assumes nothing


def test_in_a_known_share_of_batches_the_lessons_are_flipped_or_follow_another_rule():
    x, fix, ok, taught, fresh = stream(0)
    wrong = (ok != taught).reshape(-1, 50).mean(axis=1)
    assert (wrong == 1).mean() == 0.15                                          # flipped
    assert ((wrong > 0) & (wrong < 1)).mean() == 0.15                           # decided by the sign of another input
    assert len(fresh[0]) == 20_000
    lift = fresh[1] == 1                                                        # in truth "lift" works nine times in ten where the first input is positive
    assert fresh[2][lift & (fresh[0][:, 0] > 0)].mean() > 0.88 > 0.12 > fresh[2][lift & (fresh[0][:, 0] < 0)].mean()


def practice_file(folder, n, x, **entry):
    np.savez(folder / f"{n}.npz", **{"alarm_row": 7, "alarm_name": "slip", "fix": "lift", "ok": True, "hard_contact": False, "x": np.full(4, x)} | entry)


def test_saved_practice_is_read_in_the_order_it_was_run_and_only_where_the_alarm_fired(tmp_path):
    for n in range(12):
        practice_file(tmp_path, n, float(n))
    practice_file(tmp_path, 3, 3.0, fix="home", hard_contact=True)
    practice_file(tmp_path, 5, 5.0, ok=False)
    np.savez(tmp_path / "6.npz", alarm_row=-1, ok=True)
    np.savez(tmp_path / "4242.tmp.12.npz", alarm_row=7)                         # a learner is writing this one
    x, fix, ok = saved(tmp_path)
    assert x[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    assert fix.tolist() == [1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1]
    assert ok.tolist() == [True, True, True, False, True, False, True, True, True, True, True]


def test_a_replay_judges_every_refit_after_the_first(tmp_path):
    for n, (x, fix, ok) in enumerate(zip(*decisions(100, np.random.default_rng(0)))):
        practice_file(tmp_path, n, x, fix=("carry on", "lift", "home")[fix], ok=ok)
    out = replay(tmp_path)
    assert (out["decisions"], out["refits_judged"]) == (100, 1)
    assert out["disagreements_with_no_higher"]["t"] == out["accepted"]["no higher"] - out["accepted"]["t"]


def test_replayed_through_the_rule_in_learner_py_the_networks_in_use_are_the_ones_the_learner_kept():
    x, fix, ok = decisions(150, np.random.default_rng(0))
    learner = Learner(("carry on", "lift", "home"))
    for row in zip(x, fix, ok):
        learner.learn("slip", row[0], learner.table.fixes[row[1]], row[2])
    nets, protected = list(refits(x, fix, ok)), np.arange(150) % 5 == 4
    memory = np.array([losses(chance(net, x[protected], fix[protected]), ok[protected]) for net in nets])
    values = [net.value(x[:5]).tolist() for net in nets]
    assert values[0] != values[1] != values[2] != values[0]
    assert learner.net.value(x[:5]).tolist() == values[in_use(memory, RULES["no higher"])[-1]]
