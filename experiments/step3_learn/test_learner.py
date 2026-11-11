import numpy as np

from experiments.step3_learn.learner import Ensemble, Learner, Table

FIXES = ("carry on", "lift", "home")
RATES = {"missed grasp": (0.1, 0.3, 0.8), "bump": (0.9, 0.6, 0.5)}     # true success rate of each fix


def practised(decisions=300):
    world, table = np.random.default_rng(0), Table(FIXES)
    for n in range(decisions):
        name = ("missed grasp", "bump")[n % 2]
        fix = table.explore(name, np.random.default_rng(n))
        table.learn(name, fix, world.random() < RATES[name][FIXES.index(fix)])
    return table


def two_kinds_under_one_name(n=600, seed=0):
    """The sign of the first input decides whether "lift" or "home" works; the failure's name says nothing."""
    rng = np.random.default_rng(seed)
    x, fix = rng.normal(size=(n, 4)), rng.integers(3, size=n)
    return x, fix, np.where(x[:, 0] > 0, fix == 1, fix == 2)


def taught(decisions, learner=None, name=lambda x: "slip", ok=lambda i, x, fix, ok: ok, seed=0):
    learner = learner or Learner(FIXES)
    for i, (x, fix, right) in enumerate(zip(*two_kinds_under_one_name(decisions, seed))):
        learner.learn(name(x), x, FIXES[fix], ok(i, x, fix, right))
    return learner


def test_practice_finds_the_best_fix_for_each_failure_name():
    table = practised()
    assert table.best("missed grasp") == "home"
    assert table.best("bump") == "carry on"


def test_practice_stops_spending_tries_on_a_fix_that_has_shown_itself_worse():
    tries = practised().counts["missed grasp"].sum(axis=1)
    assert tries[2] > 3 * (tries[0] + tries[1])


def test_a_failure_name_never_practised_gets_the_first_fix():
    assert Table(FIXES).best("never seen") == "carry on"


def test_one_lucky_try_does_not_displace_a_well_tested_fix():
    table = Table(FIXES)
    for n in range(100):
        table.learn("drop", "carry on", n % 10 < 1)
        table.learn("drop", "lift", n % 10 < 6)      # 60 of 100: a lower mean than 1 of 1
    table.learn("drop", "home", True)
    assert table.best("drop") == "lift"


def test_a_fix_replaces_doing_nothing_only_when_it_is_very_probably_better():
    table = Table(FIXES)
    for n in range(30):
        table.learn("slip", "carry on", n < 12)
        table.learn("slip", "lift", n < 16)          # better in practice, but that could be luck
    assert table.best("slip") == "carry on"
    for n in range(30):
        table.learn("slip", "lift", True)
    assert table.best("slip") == "lift"


def test_a_fix_that_always_worked_does_not_replace_doing_nothing_that_always_worked_too_however_many_the_tries():
    table = Table(FIXES)
    for n in range(5000):
        table.learn("bump", "lift", True)
        if n < 4000:
            table.learn("bump", "carry on", True)    # the chance that "lift" is the better one is 5001 in 9002
    assert table.best("bump") == "carry on"


def test_the_network_tells_apart_two_failures_with_one_name_that_need_different_fixes():
    net = Ensemble(len(FIXES)).fit(*two_kinds_under_one_name())
    assert net.value(np.array([2.0, 0, 0, 0])).argmax() == 1
    assert net.value(np.array([-2.0, 0, 0, 0])).argmax() == 2


def test_the_same_practice_gives_the_same_network():
    data = two_kinds_under_one_name(100)
    x = np.ones(4)
    assert (Ensemble(len(FIXES)).fit(*data).value(x) == Ensemble(len(FIXES)).fit(*data).value(x)).all()


def test_an_input_far_outside_practice_counts_as_the_edge_of_practice():
    net = Ensemble(len(FIXES)).fit(*two_kinds_under_one_name())
    assert (net.value(np.array([0.2, 0, 0, 50.0])) == net.value(np.array([0.2, 0, 0, 5.0]))).all()


def test_the_learner_keeps_learning_and_its_networks_take_over_once_they_predict_better_than_the_table():
    learner = Learner(FIXES)
    assert learner.best("slip", np.array([2.0, 0, 0, 0])) == "carry on"
    taught(600, learner)
    assert learner.trusted
    assert learner.best("slip", np.array([2.0, 0, 0, 0])) == "lift"
    assert learner.best("slip", np.array([-2.0, 0, 0, 0])) == "home"
    assert learner.best("never seen", np.array([2.0, 0, 0, 0])) == "carry on"


def test_the_table_decides_when_the_networks_predict_no_better_than_it_does():
    rng = np.random.default_rng(1)
    learner = Learner(FIXES)
    for x in rng.normal(size=(600, 4)):                                    # the inputs are noise: only the name matters
        name, fix = ("missed grasp", "bump")[int(rng.integers(2))], int(rng.integers(3))
        learner.learn(name, x, FIXES[fix], rng.random() < RATES[name][fix])
    assert not learner.trusted
    assert learner.best("missed grasp", np.zeros(4)) == "home" and learner.best("bump", np.zeros(4)) == "carry on"


def test_a_new_network_that_predicts_the_protected_memory_worse_is_thrown_away():
    learner = taught(400)
    before = learner.net
    taught(400, learner, seed=1, ok=lambda i, x, fix, ok: ok if i % 5 == 4 else not ok)   # poisoned lessons, honest memory
    assert learner.net is before
    assert learner.best("slip", np.array([2.0, 0, 0, 0])) == "lift"


def test_in_practice_it_does_not_try_a_fix_it_can_already_see_will_fail():
    learner = taught(600)
    tried = {learner.explore("slip", np.array([2.0, 0, 0, 0]), np.random.default_rng(n)) for n in range(200)}
    assert "home" not in tried and "lift" in tried            # for inputs like this one "home" never worked
    fresh = Learner(FIXES)
    assert {fresh.explore("slip", np.zeros(4), np.random.default_rng(n)) for n in range(200)} == set(FIXES)
