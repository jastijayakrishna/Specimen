import numpy as np
import pytest

from catch.world import SEEDS_PER_JOB, seed
from experiments.step8_pick import things as bank
from experiments.step8_pick.learn import ENOUGH, FOUND, LOOKS, SEARCH
from experiments.step8_pick.live import (CANDIDATES, CONFIRM, FIRST, FRESH, FRICTION, MASS, PROOF, GENERATION, MEASURE, POOL, SEQUENCES, SLOTS, STEP, THINGS, Memory, Saved, meet, search, seed_index,
                                         sequence, table, things)
from experiments.step8_pick.motion import BOX, NEUTRAL
from experiments.step8_pick.things import HALF, JOB

D = len(BOX)
A_FEEL, B_FEEL = np.array([0.04, 8.0]), np.array([0.06, 2.0])                   # what the two made-up kinds of thing feel like: finger gap, load


def suits(kind, point) -> bool:
    """The motions that pick a made-up thing of each kind: a quarter of the box for the first, a sixth for the second, and no motion both."""
    return (point[0] > 0.5 and point[-1] < 0.5) if kind == 0 else (point[1] > 0.6 and point[0] < 0.4)


class World:
    """Made-up things. kind[t]: 0 or 1 as above, or None for a thing no motion helps. base: the unchanged way's chance on every
    thing; a motion that suits has 0.9, any other `other`. A try's luck is fixed by the thing and the try's number."""

    def __init__(self, kinds, base=0.05, other=0.05, luck=0, good=0.9):
        self.kinds, self.base, self.other, self.luck, self.good = kinds, base, other, luck, good

    def rate(self, t, point) -> float:
        return self.base if point is None else self.good if self.kinds[t] is not None and suits(self.kinds[t], point) else self.other

    def __call__(self, t, n, point):
        rng = np.random.default_rng([self.luck, t, n])
        return bool(rng.random() < self.rate(t, point)), (B_FEEL if self.kinds[t] else A_FEEL) * (1 + 0.05 * rng.standard_normal(2))


def one(world, t=0):
    """The attempt function of one made-up thing, as `sequence` hands it to `meet`."""
    n = iter(range(10_000))
    return lambda point: world(t, next(n), point)


def test_the_live_things_are_heavy_and_slippery_things_of_the_banks_sizes_and_none_of_them_is_a_banks_thing():
    a = things()
    assert np.array_equal(a, things()) and a.shape == (THINGS, 3) and THINGS >= 120
    for column, (low, high) in zip(a.T, (MASS, FRICTION, HALF)):
        assert low <= column.min() and column.max() <= high and column.max() - column.min() > 0.5 * (high - low) * (0.5 if low < 0.1 or high > 10 else 1)
    assert not np.isin(a[:, 0], bank.things()[:, 0]).any()


def test_every_live_try_has_a_seed_of_its_own_that_no_earlier_work_used():
    learning = [seed_index(k, t, n) for k in range(SEQUENCES) for t in range(THINGS) for n in range(SLOTS)]
    measuring = [seed_index(k, t, SLOTS + j) for k in range(SEQUENCES) for t in range(THINGS) for j in range(MEASURE)]
    assert len(set(learning)) == len(learning) and len(set(measuring)) == THINGS * MEASURE and not set(learning) & set(measuring)      # the measuring starts of a thing are the same in every sequence
    assert min(learning + measuring) == FIRST + 1 and max(learning + measuring) < SEEDS_PER_JOB and seed("live", JOB, max(measuring)) > 0      # the block is live learning's own (tests/test_world.py); FIRST draws the things
    assert SLOTS == 2 * LOOKS[0] + SEARCH + 2 * PROOF[-1]   # the most tries one meeting can take: the unchanged way twice over, the search, both ways afresh in the proof
    assert FIRST >= 66_000 and len(PROOF) == len(LOOKS)      # the third and fourth versions' tries took indices 1 to 66,000; learn.proven shares its 5% among as many looks


def among(point, points) -> bool:
    return any((point == other).all() for other in points)


def test_a_search_in_which_nothing_works_swaps_the_worse_half_for_changed_copies_every_few_tries_and_spends_all_its_tries():
    start = np.random.default_rng(0).random((CANDIDATES, D))
    find, tries = search(lambda point: False, np.random.default_rng(1), start)
    points = [p for p, _ in tries]
    assert find is None and len(tries) == SEARCH and not any(ok for _, ok in tries) and all((0 <= p).all() and (p <= 1).all() for p in points)
    assert all(among(p, start) for p in points[:GENERATION])                                    # the first tries go to the starting candidates only
    tried = np.array([sum((p == s).all() for p in points[:GENERATION]) for s in start])
    keep = start[np.argsort(tried, kind="stable")[:CANDIDATES // 2]]                            # nothing worked, so the least tried have the higher posterior means; on a tie the earlier stays
    second = points[GENERATION:2 * GENERATION]
    copies = {p.tobytes(): p for p in second if not among(p, start)}
    assert all(among(p, keep) for p in second if among(p, start)) and 1 <= len(copies) <= CANDIDATES // 2
    assert all(min(np.abs(p - k).mean() for k in keep) < 1.5 * STEP for p in copies.values())  # a copy is a small step from one that stayed
    assert CANDIDATES < len({p.tobytes() for p in points}) <= CANDIDATES + (SEARCH // GENERATION - 1) * (CANDIDATES // 2)


def test_the_find_is_the_first_candidate_to_have_worked_three_times_and_more_often_than_not():
    start, luck = np.random.default_rng(0).random((2, D)), iter([True, False, False, False, True, True, True, True])

    def attempt(point):                                     # only the first candidate ever works, in this order of luck
        return among(point, start[:1]) and next(luck)
    find, tries = search(attempt, np.random.default_rng(1), start)
    own = [ok for p, ok in tries if (p == find).all()]
    assert (find == start[0]).all() and own == [True, False, False, False, True, True, True] and tries[-1][1]      # 3 of 6 was not more often than not; 4 of 7 is
    find, tries = search(lambda point: among(point, start[1:]), np.random.default_rng(1), start)
    assert (find == start[1]).all() and sum(ok for _, ok in tries) == FOUND and tries[-1][1]


def test_the_search_stops_early_only_when_it_is_told_there_is_no_hope_and_not_before_three_tries():
    start, asked = np.random.default_rng(0).random((CANDIDATES, D)), []

    def hope(points, worked, tried):
        asked.append(int(tried.sum()))
        return 0.05 if tried.sum() >= 5 else 0.5
    find, tries = search(lambda point: False, np.random.default_rng(1), start, hope)
    assert find is None and len(tries) == 5 and asked == [3, 4, 5]


def test_a_thing_the_unchanged_way_picks_is_left_alone_after_its_first_tries():
    m, feel, tries = meet(one(World([0], base=1.0)), np.random.default_rng(0))
    assert m == {"unchanged_ok": 4, "hard": False, "tries_search": 0, "tries_proof": 0, "adopted": None, "tries": 4}
    assert np.allclose(feel, A_FEEL, rtol=0.2) and [ok for _, ok in tries] == [True] * 4 and all((p == NEUTRAL).all() for p, _ in tries)


def test_a_motion_that_picks_a_hard_thing_is_found_proven_on_fresh_tries_against_the_unchanged_way_and_adopted():
    world = World([None], base=0.0, other=1.0)             # the unchanged way never picks it, any motion always
    m, feel, tries = meet(one(world), np.random.default_rng(1))
    found = np.array(m["adopted"])
    assert m["unchanged_ok"] == 0 and m["hard"] and FOUND <= m["tries_search"] <= 2 * CANDIDATES + 1 and sum((p == found).all() for p, _ in tries[8:8 + m["tries_search"]]) == FOUND
    assert m["tries_proof"] == 16                           # 8 fresh tries of the find and 8 fresh of the unchanged way: the first look proves it
    assert all((p == found).all() and ok for p, ok in tries[-16:-8]) and all((p == NEUTRAL).all() and not ok for p, ok in tries[-8:])
    assert m["tries"] == 8 + m["tries_search"] + 16 == len(tries)
    world = World([None], base=0.0, other=0.5)              # a motion that works half the time needs the later looks, with fresh unchanged tries too
    m, feel, tries = meet(one(world), np.random.default_rng(1))
    assert m["tries_proof"] in (16, 32, 48) and m["tries"] == 8 + m["tries_search"] + m["tries_proof"] == len(tries)


def test_where_no_motion_beats_the_unchanged_way_one_is_adopted_in_at_most_about_one_meeting_in_twenty():
    world, rng = World([None] * 400, base=0.4, other=0.4), np.random.default_rng(2)
    meetings = [meet(one(world, t), rng)[0] for t in range(400)]
    assert sum(m["unchanged_ok"] < ENOUGH for m in meetings) > 150 and sum(m["adopted"] is not None for m in meetings) <= 400 * 0.05 * 1.5


def taught() -> Memory:
    """A memory that has met eight things of each kind and tried the same 30 motions on each."""
    memory, rng = Memory(), np.random.default_rng(0)
    world = World([0, 1] * 8, luck=5)
    for t in range(16):
        feel = np.mean([world(t, n, None)[1] for n in range(4)], axis=0)
        memory.add(feel, [(p, world(t, 4 + n, p)[0]) for n, p in enumerate(rng.random((30, D)))], rng)
    return memory


def test_the_memory_is_networks_that_learn_from_the_tries_which_motion_suits_which_feel_and_start_a_search_there():
    memory, rng = taught(), np.random.default_rng(1)
    pool = rng.random((POOL, D))
    for kind, feel in enumerate((A_FEEL, B_FEEL)):
        chances = memory.chances(feel, pool)
        good = np.array([suits(kind, p) for p in pool])
        assert chances.shape == (5, POOL) and chances[:, good].mean() > 0.6 and chances[:, ~good].mean() < 0.2
        start = memory.start(feel, pool, rng)
        assert start.shape == (CANDIDATES, D) and sum(suits(kind, p) for p in start[:CANDIDATES - FRESH]) >= CANDIDATES - FRESH - 1
        assert np.array_equal(start[CANDIDATES - FRESH:], pool[:FRESH]) and len({p.tobytes() for p in start}) == CANDIDATES       # the last are as they come, so it can still be surprised


def test_the_memory_gives_up_hope_for_a_thing_like_those_nothing_helped_once_its_own_tries_agree_and_not_when_one_contradicts():
    memory, rng = Memory(), np.random.default_rng(0)
    world = World([None, 1] * 12, other=0.0, luck=6)        # what feels like the first kind could never be helped. (After 8 things of a kind the networks still disagree and hope stays.)
    for t in range(24):
        feel = np.mean([world(t, n, None)[1] for n in range(4)], axis=0)
        memory.add(feel, [(p, world(t, 4 + n, p)[0]) for n, p in enumerate(rng.random((30, D)))], rng)
    pool, old = rng.random((POOL, D)), [0, 4]
    points, none = pool[:5], np.zeros(5)
    assert memory.hope(A_FEEL, old, pool, points, none, none) > 0.4                              # before any try of its own, "like nothing I remember" keeps half the say
    assert memory.hope(A_FEEL, old, pool, points, none, np.ones(5)) < 0.1                        # five motions failed, as the memory said they would
    assert memory.hope(A_FEEL, old, pool, points, np.array([2.0, 0, 0, 0, 0]), np.array([2.0, 1, 1, 1, 1])) > 0.5         # one worked twice: the memory is wrong here
    assert memory.hope(B_FEEL, old, pool, points, none, np.ones(5)) > 0.5                        # a thing like those that could be helped
    assert memory.hope(B_FEEL, [2, 4], pool, points, none, np.ones(5)) < memory.hope(B_FEEL, old, pool, points, none, np.ones(5))      # less hope of beating an unchanged way that works half the time


def test_a_wrong_memory_files_each_things_tries_under_another_things_feel():
    memory, rng = Memory(wrong=True), np.random.default_rng(0)
    for t in range(6):
        memory.add(np.array([float(t), 0.0]), [(NEUTRAL, True)], rng)
        filed = memory.x[:, 0]
        assert sorted(filed) == list(range(t + 1)) and (t == 0 or not (filed == np.arange(t + 1)).any())
    right = Memory()
    right.add(A_FEEL, [(NEUTRAL, True), (np.ones(D), False)], rng)
    assert np.array_equal(right.x, [[*A_FEEL, *NEUTRAL], [*A_FEEL, *np.ones(D)]])


def runs(world, things_count, repeats):
    out = {arm: [sequence(world, things_count, k, arm) for k in range(repeats)] for arm in ("none", "memory", "wrong")}
    assert all([m["thing"] for m in a] == [m["thing"] for m in b] for arm in out for a, b in zip(out["none"], out[arm]))         # an order is the same in every arm
    assert [m["thing"] for m in out["none"][0]] != [m["thing"] for m in out["none"][1]]
    return out


def test_in_a_world_of_two_kinds_the_memory_cuts_the_search_on_later_things_and_a_wrong_memory_causes_no_bad_adoption():
    world = World([0, 1] * 12)
    out = runs(world, 24, 3)
    search_tries = {arm: np.mean([[m["tries_search"] for m in run] for run in out[arm]], axis=0) for arm in out}
    assert search_tries["memory"][12:].mean() < 0.6 * search_tries["none"][12:].mean() and search_tries["memory"][12:].mean() < 0.7 * search_tries["memory"][:4].mean()
    assert search_tries["wrong"].mean() < 1.5 * search_tries["none"].mean()
    adopted = [m for arm in out for run in out[arm] for m in run if m["adopted"] is not None]
    assert len(adopted) > 0.8 * 3 * 3 * 24 and all(suits(world.kinds[m["thing"]], np.array(m["adopted"])) for m in adopted)        # every adopted motion truly picks its thing
    assert all(m["measured"] is None or len(m["measured"]) == MEASURE for run in out["memory"] for m in run)


def test_where_half_the_things_cannot_be_helped_the_memory_learns_to_give_up_on_them_and_loses_few_it_could_have_helped():
    world = World([None, 1] * 12)
    out = runs(world, 24, 3)
    late = {arm: [m for run in out[arm] for m in run[12:]] for arm in out}
    hopeless = {arm: np.mean([m["tries_search"] for m in late[arm] if world.kinds[m["thing"]] is None]) for arm in out}
    helped = {arm: np.mean([m["adopted"] is not None for m in late[arm] if world.kinds[m["thing"]] == 1]) for arm in out}
    assert hopeless["none"] == SEARCH and hopeless["memory"] < 0.4 * SEARCH and helped["memory"] > helped["none"] - 0.15
    assert not any(m["adopted"] is not None for arm in out for run in out[arm] for m in run if world.kinds[m["thing"]] is None)


def test_a_sequence_stopped_and_started_again_equals_one_run_in_one_go(tmp_path):
    world = World([0, 1, None] * 4, luck=3)
    whole = sequence(Saved(tmp_path / "whole.csv", world), 12, 0, "memory")

    class Stop(Exception):
        pass

    def stopping(after):
        left = iter(range(after))

        def run(t, n, point):
            if next(left, None) is None:
                raise Stop
            return world(t, n, point)
        return run
    for after in (37, 90, 10_000):                          # stopped twice, in the middle of a search and wherever the 90th new try falls
        try:
            parts = sequence(Saved(tmp_path / "parts.csv", stopping(after)), 12, 0, "memory")
        except Stop:
            pass
    assert parts == whole and (tmp_path / "parts.csv").read_text() == (tmp_path / "whole.csv").read_text()
    assert len((tmp_path / "whole.csv").read_text().splitlines()) == sum(m["tries"] + (MEASURE if m["adopted"] is not None else 0) for m in whole)
    with pytest.raises(AssertionError):                     # a saved try of another motion is not passed off as the one asked for
        Saved(tmp_path / "whole.csv", world)(whole[0]["thing"], 0, np.ones(D))


def test_the_table_counts_by_third_of_the_sequence_and_holds_the_pass_rule_against_it():
    def record(position, thing, unchanged_ok, search_tries, measured=None):
        return {"position": position, "thing": thing, "unchanged_ok": unchanged_ok, "hard": unchanged_ok < ENOUGH, "tries_search": search_tries, "tries_proof": 8 if measured else 0, "adopted": [0.5] * D if measured else None,
                "tries": 4 + search_tries + (8 if measured else 0), "measured": measured and [True] * measured + [False] * (MEASURE - measured)}
    unchanged = np.zeros((6, MEASURE), dtype=bool)
    unchanged[:, :3] = True                                 # the unchanged way picks every thing 3 times of 12
    unchanged[1] = True                                     # and thing 1 every time
    none = [[record(0, 0, 0, 40), record(1, 1, 4, 0), record(2, 2, 1, 30, 9), record(3, 3, 0, 40), record(4, 4, 2, 20, 12), record(5, 5, 0, 40)]]
    memory = [[record(0, 0, 0, 40), record(1, 1, 4, 0), record(2, 2, 1, 10, 9), record(3, 3, 0, 5), record(4, 4, 2, 4, 3), record(5, 5, 0, 6, 12)]]
    out = table({"none": none, "memory": memory, "wrong": none}, unchanged)
    assert out["none"]["search_tries_per_hard_thing_by_third"] == [40, 35, 30] and out["memory"]["search_tries_per_hard_thing_by_third"] == [40, 7.5, 5]
    assert out["none"]["hard_things"] == 5 and out["none"]["hard_things_with_an_adoption"] == 2 / 5 and out["memory"]["tries"] == 4 * 6 + 65 + 3 * 8
    assert out["none"]["adoptions_no_better_than_unchanged"] == [0, 6] and out["memory"]["adoptions_no_better_than_unchanged"] == [1, 6]       # 3 of 12 against 3 of 12
    low, high = out["memory"]["adoptions_no_better_than_unchanged_interval"]
    assert low == pytest.approx(0.0042, abs=1e-4) and high == pytest.approx(0.6412, abs=1e-4)                                                 # the exact 95% interval of 1 in 6
    assert out["none"]["success_after_by_third"] == [(3 + 12) / 24, (9 + 3) / 24, (12 + 3) / 24] and out["memory"]["success_after_by_third"][2] == (3 + 12) / 24
    paired = out["memory"]["late_hard_things_search_tries_against_no_memory"]
    assert paired["things"] == 2 and paired["mean"] == (4 - 20 + 6 - 40) / 2 and paired["ci95"][1] < 0      # things 4 and 5, met in both arms at the same place
    assert out["memory"]["late_things_success_after_against_no_memory"] == {"things": 2, "mean": (3 / 12 - 1 + 1 - 3 / 12) / 2, "ci95": pytest.approx([-0.75, 0.75])}
    assert out["success_unchanged"] == (5 * 3 + 12) / 72
    rule = out["pass_rule"]
    assert rule["1_search_shorter_late_than_early_and_than_without_memory"] and not rule["2_bad_adoptions_at_most_5_percent_in_every_arm"]
    assert not rule["3_success_late_higher_with_memory"] and rule["4_wrong_memory_costs_at_most_1.5_times_the_tries_and_keeps_2"]
    assert out["memory"]["late_hard_things_search_tries_against_wrong_memory"] == paired and rule["5_recognition_by_feel_fewer_late_search_tries_than_the_wrong_memory"]     # here the wrong memory's meetings are the no-memory ones


def test_the_proof_never_counts_the_first_tries_that_made_the_robot_search_because_they_went_badly_by_selection():
    world, rng = World([None] * 600, base=0.6, other=0.6), np.random.default_rng(5)       # nothing beats the unchanged way, which often looks bad in its first 4 tries
    meetings = [meet(one(world, t), rng)[0] for t in range(600)]
    assert sum(m["unchanged_ok"] < ENOUGH for m in meetings) > 250 and sum(m["adopted"] is not None for m in meetings) <= 600 * 0.05


def scripted(results):
    """The attempt function of a thing whose unchanged tries go as listed, and whose motions never work."""
    left = iter(results)
    return lambda point: (next(left, False) if point is None else False, A_FEEL)


def test_a_thing_whose_first_tries_went_badly_gets_as_many_again_and_is_searched_on_only_if_it_stays_bad():
    m, _, tries = meet(scripted([False, False, True, True] + [True] * 4), np.random.default_rng(0))
    assert m == {"unchanged_ok": 2, "hard": False, "tries_search": 0, "tries_proof": 0, "adopted": None, "tries": 8} and len(tries) == 8   # bad luck: 6 of 8
    m, _, _ = meet(scripted([False, False, True, True] + [False, True, False, True]), np.random.default_rng(0))
    assert m["hard"] and m["tries_search"] > 0 and 4 == CONFIRM                                                            # 4 of 8: searched on


def test_the_proof_is_large_enough_to_adopt_a_motion_that_works_half_the_time_against_a_tenth_in_most_of_the_meetings_that_find_it():
    world, rng = World([0] * 200, base=0.1, other=0.1, good=0.5), np.random.default_rng(7)
    meetings = [meet(one(world, t), rng)[0] for t in range(200)]
    assert sum(m["adopted"] is not None for m in meetings) >= 0.45 * sum(m["hard"] for m in meetings)        # measured: 60%; with 12 tries a way, 28%
