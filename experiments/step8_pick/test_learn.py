import numpy as np

from experiments.step8_pick.learn import LOOKS, PRIOR, Memory, meet, sequence
from experiments.step8_pick.things import DIALS

D, N = len(DIALS), 20


def made_up(rates, rng, feel):
    """A bank of things: rates[thing, setting] are the chances each setting works; feel[thing] is what each feels like."""
    ok = rng.random((len(rates), D, N)) < np.asarray(rates)[:, :, None]
    felt = np.asarray(feel, dtype=float)[:, None, :] + 0.01 * rng.standard_normal((len(rates), N, 4))
    return ok, felt


def kind(best, base=0.0):
    rates = np.full(D, 0.1)
    rates[0], rates[best] = base, 0.95
    return rates


def test_memory_is_flat_when_empty_favours_what_worked_on_a_thing_that_felt_alike_and_never_counts_for_more_than_a_few_tries():
    memory, a_feel, b_feel = Memory(), np.array([1.0, 5.0, 0.0, 100.0]), np.array([3.0, 1.0, 0.0, 60.0])
    a, b = memory.prior(a_feel)
    assert (a == 1).all() and (b == 1).all()
    for feel, best in ((a_feel, 3), (b_feel, 9)):
        worked = np.zeros(D)
        worked[best] = 10
        memory.add(feel, worked, np.full(D, 10.0))
    a, b = memory.prior(a_feel)
    assert a.argmax() == 3 and (a + b - 2).max() <= PRIOR + 1e-9 and a[3] / (a[3] + b[3]) > 0.7 > a[9] / (a[9] + b[9])
    a, b = memory.prior(b_feel)
    assert a.argmax() == 9


def test_a_thing_the_unchanged_way_picks_is_left_alone_after_five_tries():
    rng = np.random.default_rng(0)
    ok, felt = made_up([kind(3, base=1.0)], rng, [[1, 1, 1, 1]])
    assert meet(ok[0], felt[0], rng) == {"tries_unchanged": 5, "tries_search": 0, "tries_proof": 0, "adopted": 0, "tries": 5}


def test_a_setting_that_works_on_a_hard_thing_is_found_proven_on_fresh_tries_and_adopted():
    rng = np.random.default_rng(1)
    ok, felt = made_up([kind(7)], rng, [[1, 1, 1, 1]])
    ok[0, 7] = True
    m = meet(ok[0], felt[0], rng)
    assert m["adopted"] == 7 and m["tries_proof"] == LOOKS[0] and m["tries"] == 5 + m["tries_search"] + 5


def test_where_no_setting_beats_the_unchanged_way_one_is_adopted_in_at_most_about_one_meeting_in_twenty():
    rng, adopted = np.random.default_rng(2), 0
    for _ in range(400):
        ok, felt = made_up([np.full(D, 0.4)], rng, [[1, 1, 1, 1]])
        adopted += meet(ok[0], felt[0], rng)["adopted"] > 0
    assert adopted <= 400 * 0.05 * 1.5


def test_with_memory_later_things_need_fewer_search_tries_and_a_wrong_memory_costs_tries_but_no_bad_adoptions():
    rng = np.random.default_rng(3)
    rates = [kind(3) if t % 2 else kind(9) for t in range(40)]
    feel = [[1, 5, 0, 100] if t % 2 else [3, 1, 0, 60] for t in range(40)]
    search = {name: [] for name in ("none", "memory", "wrong")}
    bad = 0
    for _ in range(40):
        ok, felt = made_up(rates, rng, feel)
        for name, kwargs in (("none", {"remember": False}), ("memory", {"remember": True}), ("wrong", {"remember": True, "wrong": True})):
            run = sequence(ok, felt, rng, **kwargs)
            search[name].append([m["tries_search"] for m in sorted(run, key=lambda m: m["position"])])
            bad += sum(m["adopted"] > 0 and m["rate_after"] <= m["rate_unchanged"] for m in run)
    none, memory, wrong = (np.mean(search[k], axis=0) for k in search)
    assert memory[20:].mean() < 0.5 * none[20:].mean() and memory[20:].mean() < 0.6 * memory[:4].mean()
    assert wrong.mean() < 2 * none.mean() and bad == 0
