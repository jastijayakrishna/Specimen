import numpy as np

from experiments.step8_pick.learn import LOOKS, Memory, meet, sequence
from experiments.step8_pick.things import DIALS

D, N = len(DIALS), 16


def made_up(rates, rng, feel):
    """A bank of things: rates[thing, setting] are the chances each setting works; feel[thing] is what each feels like."""
    ok = rng.random((len(rates), D, N)) < np.asarray(rates)[:, :, None]
    felt = np.asarray(feel, dtype=float)[:, None, :] + 0.01 * rng.standard_normal((len(rates), N, 2))
    return ok, felt


def kind(best, base=0.0):
    rates = np.full(D, 0.1)
    rates[0], rates[best] = base, 0.95
    return rates


def test_memory_takes_a_thing_for_the_remembered_one_it_feels_like_until_its_own_tries_say_otherwise():
    memory, a_feel, b_feel, none = Memory(), np.array([1.0, 5.0]), np.array([3.0, 1.0]), np.zeros(D)
    assert memory.like(a_feel, none, none).tolist() == [1.0]                     # nothing remembered: it is like nothing
    for feel, best in ((a_feel, 3), (b_feel, 9)):
        worked = np.zeros(D)
        worked[best] = 10
        memory.add(feel, worked, np.full(D, 10.0))
    like = memory.like(a_feel, none, none)
    assert like.argmax() == 0 and np.isclose(like.sum(), 1)
    guesses = memory.draw(a_feel, none, none, np.random.default_rng(0), 200)
    assert guesses.shape == (200, D) and guesses.mean(axis=0).argmax() == 3
    tried = np.zeros(D)
    tried[3] = 6                                                                # it feels like the first thing, but what worked there failed six times here
    after = memory.like(a_feel, none, tried)
    assert after[0] < 0.01 and after.argmax() == 2                              # so it is like nothing remembered


def test_a_thing_the_unchanged_way_picks_is_left_alone_after_its_first_tries():
    rng = np.random.default_rng(0)
    ok, felt = made_up([kind(3, base=1.0)], rng, [[1, 1]])
    assert meet(ok[0], felt[0], rng) == {"tries_unchanged": LOOKS[0], "tries_search": 0, "tries_proof": 0, "adopted": 0, "tries": LOOKS[0]}


def test_a_setting_that_works_on_a_hard_thing_is_found_proven_on_fresh_tries_and_adopted():
    rng = np.random.default_rng(1)
    ok, felt = made_up([kind(7)], rng, [[1, 1]])
    ok[0, 7] = True
    m = meet(ok[0], felt[0], rng)
    assert m["adopted"] == 7 and m["tries_proof"] == 2 * LOOKS[0] and m["tries"] == LOOKS[0] + m["tries_search"] + 2 * LOOKS[0]      # both ways afresh


def test_where_no_setting_beats_the_unchanged_way_one_is_adopted_in_at_most_about_one_meeting_in_twenty():
    rng, adopted = np.random.default_rng(2), 0
    for _ in range(400):
        ok, felt = made_up([np.full(D, 0.4)], rng, [[1, 1]])
        adopted += meet(ok[0], felt[0], rng)["adopted"] > 0
    assert adopted <= 400 * 0.05 * 1.5


def test_with_memory_later_things_need_fewer_search_tries_and_a_wrong_memory_costs_tries_but_no_bad_adoptions():
    rng = np.random.default_rng(3)
    rates = [kind(3) if t % 2 else kind(9) for t in range(40)]
    feel = [[1, 5] if t % 2 else [3, 1] for t in range(40)]
    search = {name: [] for name in ("none", "memory", "wrong")}
    bad = 0
    for _ in range(40):
        ok, felt = made_up(rates, rng, feel)
        for name, kwargs in (("none", {"remember": False}), ("memory", {"remember": True}), ("wrong", {"remember": True, "wrong": True})):
            run = sequence(ok, felt, rng, **kwargs)
            search[name].append([m["tries_search"] for m in sorted(run, key=lambda m: m["position"])])
            bad += sum(m["adopted"] > 0 and m["rate_after"] <= m["rate_unchanged"] for m in run)
    none, memory, wrong = (np.mean(search[k], axis=0) for k in search)
    assert memory[20:].mean() < 0.6 * none[20:].mean() and memory[20:].mean() < 0.75 * memory[:4].mean()       # over 200 repeats the two shares are 0.49 and 0.64
    assert wrong.mean() < 2 * none.mean() and bad == 0


def test_the_proof_never_counts_the_first_tries_that_made_the_robot_search_because_they_went_badly_by_selection():
    rng, meetings = np.random.default_rng(6), []
    for _ in range(600):
        ok, felt = made_up([np.full(D, 0.6)], rng, [[1, 1]])        # nothing beats the unchanged way, which often looks bad in its first 4 tries
        meetings.append(meet(ok[0], felt[0], rng))
    assert sum(m["tries_search"] > 0 for m in meetings) > 250 and sum(m["adopted"] > 0 for m in meetings) <= 600 * 0.05
