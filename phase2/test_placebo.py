from types import SimpleNamespace

import numpy as np
import pytest

from catch.world import seed
from phase2 import placebo
from phase2.fixes import FIXES
from phase2.monitor import Timer
from phase2.run import setup

J = "PickCube-v1"


class Scores:
    """A stand-in for the fused monitor: its two scores are the row number and twice the row number."""
    ta, tb = 2.0, 8.0
    grip, physics = SimpleNamespace(score=lambda s: s), SimpleNamespace(score=lambda s: 2 * s)

    def reset(self, seed):
        self.seed = seed

    def check(self, rec):
        self.sensed = np.arange(1000.0)


def test_run_n_meets_a_world_of_the_kind_its_index_names_with_a_factor_from_that_kinds_hard_range_the_same_every_time():
    factors = {}
    for n in range(60):
        world, again = placebo.world("ppo", "env", seed("practice", J, 10_000 + n), n), placebo.world("ppo", "env", seed("practice", J, 10_000 + n), n)
        assert world.kind == ("slippery", "heavy", "weak joint")[n % 3] and (world.policy, world.env) == ("ppo", "env")
        low, high = placebo.HARD[world.kind]
        assert low <= world.factor <= high and world.log() == again.log()
        factors.setdefault(world.kind, []).append(world.factor)
    for kind, drawn in factors.items():
        low, high = np.log(placebo.HARD[kind])
        assert len(set(drawn)) == 20 and np.ptp(np.log(drawn)) > 0.7 * (high - low)        # spread over the range, not one value


def test_a_blind_fix_starts_at_the_control_step_at_which_the_detector_first_sees_the_alarm_row():
    for row in (0, 4, 5, 12, 49, 999):
        timer, rec = Timer(placebo.blind_step({0: row, 1: 700}, 1, np.random.default_rng(0))), SimpleNamespace(rows={"q": []}, ctrl={"action": []})
        while timer.check(rec) is None:
            assert len(rec.rows["q"]) <= row                        # the detector has not seen the alarm row yet
            rec.rows["q"] += [0] * 5                                # one control step: five recorded rows
            rec.ctrl["action"].append(0)
        assert len(rec.rows["q"]) > row


def test_the_blind_step_is_drawn_evenly_from_the_alarms_of_the_other_runs_and_never_from_the_runs_own():
    alarm_rows, rng = {0: 12, 1: 49, 2: -1, 3: 200, 4: 77}, np.random.default_rng(0)      # run 2 had no alarm
    drawn = [placebo.blind_step(alarm_rows, 1, rng) for _ in range(3000)]
    assert set(drawn) == {3, 41, 16}                                # not 10, its own
    assert all(900 < drawn.count(step) < 1100 for step in set(drawn))
    assert {placebo.blind_step(alarm_rows, 2, rng) for _ in range(200)} == {3, 10, 41, 16}
    shuffled = {4: 77, 0: 12, 3: 200, 1: 49}                        # the order the files were found in must not matter
    assert all(placebo.blind_step(shuffled, 1, np.random.default_rng(s)) == placebo.blind_step(alarm_rows, 1, np.random.default_rng(s)) for s in range(20))


def test_the_matched_blind_fix_comes_as_often_as_the_alarm_came_in_the_other_runs_and_otherwise_never():
    alarm_rows, rng = {0: 12, 1: 49, 2: -1, 3: 200, 4: 77, 5: -1, 6: -1, 7: -1}, np.random.default_rng(0)      # besides run 1: 3 alarms in 7 runs
    drawn = [placebo.matched_step(alarm_rows, 1, rng) for _ in range(7000)]
    assert set(drawn) == {3, 41, 16, placebo.LIMIT + 1}             # a step no run reaches: no fix
    assert 2800 < sum(step <= placebo.LIMIT for step in drawn) < 3200
    assert all(placebo.matched_step({0: 12, 1: 49}, 1, rng) == 3 for _ in range(50))


def test_every_arm_runs_the_same_seed_in_the_same_world_and_the_arms_differ_only_in_what_starts_which_fix(monkeypatch):
    calls = []

    def episode(env, rec, policy, job, set_name, i, monitor=None, choose=None):
        calls.append(SimpleNamespace(policy=policy, set_name=set_name, i=i, monitor=monitor, choose=choose))
        return {"q": np.zeros((7, 9))}
    monkeypatch.setattr(placebo, "episode", episode)
    monitor, moves = Scores(), []
    for n in list(range(60)) * 2:
        runs = {arm: placebo.run(J, n, arm, ("env", "rec", "ppo"), monitor, {0: 12, 1: 49, n: 300}) for arm in placebo.ARMS}
        none, catch, random_move, random_time, matched = calls[-5:]
        world = placebo.world("ppo", "env", seed("practice", J, 10_000 + n), n).log()
        assert all(c.policy.log() == world and (c.set_name, c.i) == ("clean", 9000 + n) for c in calls[-5:])
        assert all((e["world"], e["world_factor"], e["world_joint"]) == tuple(world.values()) for e in runs.values())
        assert none.monitor is None and monitor.seed == seed("practice", J, 10_000 + n)
        assert np.array_equal(runs["none"]["catch_over_threshold"], np.arange(7) / 2) and np.array_equal(runs["none"]["physics_over_threshold"], np.arange(7) / 4)
        assert catch.monitor is monitor and catch.choose(5, "drop") == "home"
        assert random_move.monitor is monitor
        moves.append(random_move.choose(5, "drop"))
        assert type(random_time.monitor) is Timer and random_time.monitor.step in (3, 10) and random_time.choose(5, "timeout") == "home"      # 61 is its own
        assert type(matched.monitor) is Timer and matched.monitor.step in (3, 10) and matched.choose(5, "timeout") == "home"      # the alarm came in both other runs
    assert moves[:60] == moves[60:] and all(10 < moves[:60].count(fix) < 30 for fix in FIXES)


def test_the_exact_mcnemar_test_is_a_two_sided_binomial_test_on_the_runs_where_one_arm_alone_succeeded():
    a = np.array([True] * 8 + [False] * 1 + [True] * 5 + [False] * 6)
    b = np.array([False] * 8 + [True] * 1 + [True] * 5 + [False] * 6)
    assert placebo.mcnemar(a, b) == {"only_catch_succeeded": 8, "only_the_other_succeeded": 1, "mcnemar_p": pytest.approx(20 / 512)}
    assert placebo.mcnemar(b, a)["mcnemar_p"] == pytest.approx(20 / 512)
    assert placebo.mcnemar(a, a) == {"only_catch_succeeded": 0, "only_the_other_succeeded": 0, "mcnemar_p": 1.0}


QUIET, OVER = np.full(6, 0.5), np.full(6, 1.5)


def test_arms_are_compared_on_the_seeds_every_arm_ran_and_recoveries_and_harms_are_counted_against_the_plain_policy_by_world(tmp_path):
    ok = {"none":        [0, 0, 1, 1, 0, 1],                        # worlds: slippery, heavy, weak joint, slippery, heavy, weak joint
          "catch":       [1, 1, 1, 0, 0, 1],
          "random_move": [1, 0, 1, 1, 0, 1],
          "random_time": [0, 1, 1, 1, 0, 0],
          "random_time_matched": [0, 0, 1, 1, 1, 1]}
    for arm, oks in ok.items():
        (tmp_path / J / arm).mkdir(parents=True)
        for n, o in enumerate(oks):
            log = {"catch_over_threshold": QUIET if n in (2, 5) else OVER, "physics_over_threshold": QUIET} if arm == "none" else {"alarm_row": np.int32(40 if n < 2 else -1)}
            np.savez(tmp_path / J / arm / f"clean_{n}.npz", ok=np.bool_(o), **log)
    for arm in ("none", "catch"):                                   # run 6 is not in every arm
        np.savez(tmp_path / J / arm / "clean_6.npz", ok=np.True_, alarm_row=np.int32(-1), catch_over_threshold=OVER, physics_over_threshold=OVER)
    out = placebo.table(J, tmp_path)
    assert out["runs"] == {"slippery": 2, "heavy": 2, "weak joint": 2, "all": 6}
    assert out["succeeded"]["none"] == {"slippery": 1, "heavy": 0, "weak joint": 2, "all": 3}
    assert [out["succeeded"][arm]["all"] for arm in placebo.ARMS[1:]] == [4, 4, 3, 4]
    assert out["fixes_started"] == {arm: {"slippery": 1, "heavy": 1, "weak joint": 0, "all": 2} for arm in placebo.ARMS[1:]}
    assert out["failures_recovered"] == {"catch": {"slippery": 1, "heavy": 1, "weak joint": 0, "all": 2},
                                         "random_move": {"slippery": 1, "heavy": 0, "weak joint": 0, "all": 1},
                                         "random_time": {"slippery": 0, "heavy": 1, "weak joint": 0, "all": 1},
                                         "random_time_matched": {"slippery": 0, "heavy": 1, "weak joint": 0, "all": 1}}
    assert out["successes_harmed"] == {"catch": {"slippery": 1, "heavy": 0, "weak joint": 0, "all": 1},
                                       "random_move": {"slippery": 0, "heavy": 0, "weak joint": 0, "all": 0},
                                       "random_time": {"slippery": 0, "heavy": 0, "weak joint": 1, "all": 1},
                                       "random_time_matched": {"slippery": 0, "heavy": 0, "weak joint": 0, "all": 0}}
    for other, only_catch, only_other in (("none", 2, 1), ("random_time", 2, 1), ("random_move", 1, 1), ("random_time_matched", 2, 2)):
        pair = out[f"catch_vs_{other}"]
        assert pair["difference"] == pytest.approx((only_catch - only_other) / 6) and pair["ci95"][0] <= pair["difference"] <= pair["ci95"][1]
        assert (pair["only_catch_succeeded"], pair["only_the_other_succeeded"], pair["mcnemar_p"]) == (only_catch, only_other, 1.0)
    old = out["false_alarms"]["thresholds_of_the_normal_world"]      # the plain policy's successes: runs 2, 3 and 5
    assert {k: (e["alarms"], e["runs"]) for k, e in old.items()} == {"slippery": (1, 1), "weak joint": (0, 2), "all": (1, 3)}


def test_a_successful_run_is_a_false_alarm_when_the_larger_of_the_two_scores_stays_over_one_for_three_rows():
    def over(*rows):
        score = QUIET.copy()
        score[list(rows)] = 1.5
        return score
    scores = [(QUIET, QUIET), (over(2, 3, 4), QUIET), (QUIET, over(1, 2, 3)), (over(2, 3), QUIET), (over(0, 1), over(2)), (over(1, 3, 5), over(1, 3, 5))]
    kinds = np.array(["slippery", "slippery", "heavy", "heavy", "heavy", "weak joint"])
    out = placebo.false_alarms(kinds, scores, np.random.default_rng(0))
    assert out["target"] == 0.05
    assert out["thresholds_of_the_normal_world"]["all"] == {"alarms": 3, "runs": 6, "rate": 0.5, "ci95": [0.1181, 0.8819]}      # exact (Clopper-Pearson)
    assert {k: (e["alarms"], e["runs"]) for k, e in out["thresholds_of_the_normal_world"].items()} == {"slippery": (1, 2), "heavy": (2, 3), "weak joint": (0, 1), "all": (3, 6)}


def test_new_thresholds_come_from_half_of_the_runs_each_at_2_5_percent_and_false_alarms_are_counted_on_the_other_half():
    def run(j):                                                     # Catch's score grows with j, the physics score falls; one-row spikes never count
        a, b = np.full(6, j + 1.0), np.full(6, 100.0 - j)
        a[3] = b[1] = 1e6
        return a, b
    scores, kinds, seen = [run(j) for j in range(100)], np.array(["slippery", "heavy"] * 50), set()
    for s in range(8):
        new = placebo.false_alarms(kinds, scores, np.random.default_rng(s))["recalibrated_on_half_of_these_runs"]
        assert new == placebo.false_alarms(kinds, scores, np.random.default_rng(s))["recalibrated_on_half_of_these_runs"]
        ta, tb = new["thresholds_over_the_old"]
        assert new["calibration_runs"] == 50 and new["all"]["runs"] == 50 and new["slippery"]["runs"] + new["heavy"]["runs"] == 50
        # With 50 runs, 2.5% is the 50th smallest: each threshold is the highest score of its half, so every run above either is in the other half.
        above = [j for j in range(100) if j + 1 > ta or 100 - j > tb]
        assert ta <= 100 and tb <= 100 and new["all"]["alarms"] == len(above) and new["slippery"]["alarms"] == sum(j % 2 == 0 for j in above)
        seen.add((ta, tb))
    assert len(seen) > 1                                            # the halves depend on the seed


def test_the_recording_runs_every_missing_run_arm_by_arm_and_gives_the_blind_arm_the_catch_arms_alarms_of_these_runs_only(tmp_path, monkeypatch):
    ran = []

    def run(job, n, arm, sim, monitor, alarm_rows):
        ran.append((arm, n, dict(alarm_rows)))
        return {"ok": np.True_, "alarm_row": np.int32(10 * n + 1)}
    monkeypatch.setattr(placebo, "DATA", tmp_path)
    monkeypatch.setattr(placebo, "setup", lambda job: "sim")
    monkeypatch.setattr(placebo, "build", lambda job, limit: "monitor")
    monkeypatch.setattr(placebo, "run", run)
    for n in (1, 7):                                                # left by an earlier, longer recording
        (tmp_path / J / "catch").mkdir(parents=True, exist_ok=True)
        np.savez(tmp_path / J / "catch" / f"clean_{n}.npz", ok=np.True_, alarm_row=np.int32(-1))
    placebo.record(J, 3)
    assert [(arm, n) for arm, n, _ in ran] == [("none", 0), ("none", 1), ("none", 2), ("catch", 0), ("catch", 2)] + [(arm, n) for arm in ("random_move", "random_time", "random_time_matched") for n in range(3)]
    assert all(rows == {0: 1, 1: -1, 2: 21} for arm, n, rows in ran if arm.startswith("random_time"))
    assert sorted(p.name for p in (tmp_path / J / "random_time").iterdir()) == ["clean_0.npz", "clean_1.npz", "clean_2.npz"]


@pytest.mark.sim
def test_in_the_simulator_the_blind_arm_goes_home_at_its_step_in_run_ns_world():
    sim = setup(J)
    e = placebo.run(J, 1, "random_time", sim, None, {0: 12, 1: 49})
    sim[0].close()
    world = placebo.world(None, None, seed("practice", J, 10_001), 1).log()
    assert e["seed"] == seed("practice", J, 10_001) and (e["world"], e["world_factor"]) == ("heavy", world["world_factor"])
    assert (e["alarm_row"], e["alarm_name"], e["fix"]) == (15, "timeout", "home") and e["fix_steps"] > 0
