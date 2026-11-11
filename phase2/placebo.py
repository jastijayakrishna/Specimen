"""Placebo controls on the policy's own failures: are the alarm's timing and the choice of fix each worth something? CPU simulator.

  python -m phase2.placebo PickCube-v1 --count N     (records runs 0 to N - 1 of every arm; can be stopped and started again)
  python -m phase2.placebo PickCube-v1 --report      (writes phase2/results/<job>_placebo.json)

Run n is the plain policy in a changed world (phase3/scenarios.py: slippery, heavy, weak joint in turn) with no
injected mishap, so every failure is the policy's own. The world's factor is drawn on a log scale from HARD: a
range for each kind around the factor at which the plain policy starts to fail, fixed after 180 plain runs on
indices 5000 to 5189, which no arm uses, and before any other arm was run. Run n uses seed index 10000 + n of
the practice range in every arm.

Arms:
- none: the plain policy. The detector then passes over the finished run, and its two scores are kept.
- catch: the fused detector's first alarm starts "home".
- random_move: the same alarm starts a fix drawn evenly from FIXES.
- random_time: no detector. "home" starts at a control step drawn evenly from the steps at which the catch arm's
  alarm started its fix in the other runs among the N, never the run's own. So N is fixed before recording: to
  record with another N, first remove data/placebo/<job>/random_time and random_time_matched.
- random_time_matched: as random_time, but a run gets its blind fix only with the chance that the alarm came in
  the other runs, so this arm fixes about as often as the catch arm and differs from it only in which runs and when.

The report compares the arms on the seeds every arm has run. From the plain policy's successful runs it also gives
the detector's false alarms in changed worlds: with its thresholds from the normal world, and with both thresholds
set again on a random half of these runs (each at 2.5%, as in `build`) and the alarms counted on the other half.
With fewer than 39 runs in that half the new thresholds are infinite.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from catch.calibrate import conformal_threshold
from catch.score import first_alarm, held_score
from catch.world import CTRL_HZ, SIM_HZ, seed
from phase2 import report
from phase2.fixes import FIXES
from phase2.monitor import Timer, build
from phase2.run import LIMIT, episode, setup
from phase3.run import save
from phase3.scenarios import KINDS, World
from policy_false_alarms import rate

DATA = Path("data/placebo")
ARMS = ("none", "catch", "random_move", "random_time", "random_time_matched")      # recorded in this order: the blind arms need every catch run
HARD = {"slippery": (0.015, 0.06), "heavy": (0.02, 0.04), "weak joint": (0.003, 0.1)}


def world(ppo, env, s, n):
    """Run n's changed world, from the run's seed s: the same in every arm."""
    rng = np.random.default_rng(s + 2)                       # as phase3/run.py seeds its test worlds
    out = World(ppo, env, KINDS[1 + n % 3], rng)
    out.factor = float(np.exp(rng.uniform(*np.log(HARD[out.kind]))))
    return out


def blind_step(alarm_rows, n, rng):
    """The control step at which run n's blind fix starts: the step at which the alarm started the fix in another run."""
    return int(rng.choice([row * CTRL_HZ // SIM_HZ + 1 for i, row in sorted(alarm_rows.items()) if i != n and row >= 0]))


def matched_step(alarm_rows, n, rng):
    """A blind_step with the chance that the alarm came in another run, else a step no run reaches."""
    came = np.mean([row >= 0 for i, row in alarm_rows.items() if i != n])
    return blind_step(alarm_rows, n, rng) if rng.random() < came else LIMIT + 1


def run(job, n, arm, sim, monitor, alarm_rows):
    """Run n of one arm. alarm_rows: {run: the catch arm's alarm row, or -1}; only the blind arms read it."""
    env, rec, ppo = sim
    s = seed("practice", job, 10_000 + n)                    # the seed `episode` gives run 9000 + n
    policy, rng = world(ppo, env, s, n), np.random.default_rng([s, ARMS.index(arm)])
    if arm == "none":
        e = episode(env, rec, policy, job, "clean", 9000 + n)
        monitor.reset(s)
        monitor.check(rec)                                   # senses the finished run
        rows = len(e["q"])
        e.update(catch_over_threshold=monitor.grip.score(monitor.sensed)[:rows] / monitor.ta,
                 physics_over_threshold=monitor.physics.score(monitor.sensed)[:rows] / monitor.tb)
    elif arm.startswith("random_time"):
        step = (blind_step if arm == "random_time" else matched_step)(alarm_rows, n, rng)
        e = episode(env, rec, policy, job, "clean", 9000 + n, Timer(step), lambda row, name: "home")
    else:
        fix = "home" if arm == "catch" else str(rng.choice(list(FIXES)))
        e = episode(env, rec, policy, job, "clean", 9000 + n, monitor, lambda row, name: fix)
    return e | policy.log()


def record(job, count):
    sim, monitor = setup(job), build(job, LIMIT)
    for arm in ARMS:
        alarm_rows = {n: e["alarm_row"] for n, e in report.load(DATA / job / "catch", "clean").items() if n < count}
        todo, t0 = [n for n in range(count) if not (DATA / job / arm / f"clean_{n}.npz").exists()], time.time()
        for n in todo:
            save(DATA / job / arm / f"clean_{n}.npz", run(job, n, arm, sim, monitor, alarm_rows))
        print(f"{job} {arm}: {len(todo)} new runs in {time.time() - t0:.0f} s", flush=True)


def mcnemar(a, b):
    """The exact McNemar test of catch (a) against another arm (b): a two-sided binomial test on the runs where one alone succeeded."""
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    return {"only_catch_succeeded": only_a, "only_the_other_succeeded": only_b,
            "mcnemar_p": float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0}


def false_alarms(kinds, scores, rng):
    """Alarms in successful runs. scores: per run, (Catch's score, the physics checks' score) for every row, each over its threshold."""
    def rates(alarm, kind):
        return {k: rate(alarm[kind == k].sum(), (kind == k).sum()) for k in KINDS[1:] if (kind == k).any()} | {"all": rate(alarm.sum(), len(alarm))}

    def alarms(runs, ta=1.0, tb=1.0):
        return np.array([first_alarm(np.maximum(scores[i][0] / ta, scores[i][1] / tb), 1.0) is not None for i in runs])
    order = rng.permutation(len(scores))
    calib, rest = order[:len(order) // 2], order[len(order) // 2:]
    ta, tb = (conformal_threshold([held_score(scores[i][d]).max() for i in calib], 0.025) for d in (0, 1))
    return {"target": 0.05, "thresholds_of_the_normal_world": rates(alarms(range(len(scores))), kinds),
            "recalibrated_on_half_of_these_runs": {"calibration_runs": len(calib), "thresholds_over_the_old": [ta, tb]} | rates(alarms(rest, ta, tb), kinds[rest])}


def table(job, data=DATA):
    rng, runs = np.random.default_rng(0), {arm: report.load(data / job / arm, "clean") for arm in ARMS}
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    kinds = np.array([KINDS[1 + n % 3] for n in seeds])
    ok = {arm: np.array([runs[arm][n]["ok"] for n in seeds]) for arm in ARMS}

    def by_kind(hit):
        return {k: int(hit[kinds == k].sum()) for k in KINDS[1:]} | {"all": int(hit.sum())}
    out = {"runs": by_kind(np.ones(len(seeds), dtype=bool)), "succeeded": {arm: by_kind(ok[arm]) for arm in ARMS},
           "fixes_started": {arm: by_kind(np.array([runs[arm][n]["alarm_row"] >= 0 for n in seeds])) for arm in ARMS[1:]},
           "failures_recovered": {arm: by_kind(~ok["none"] & ok[arm]) for arm in ARMS[1:]},
           "successes_harmed": {arm: by_kind(ok["none"] & ~ok[arm]) for arm in ARMS[1:]}}
    for other in ("none", "random_time", "random_time_matched", "random_move"):
        out[f"catch_vs_{other}"] = report.paired(ok["catch"], ok[other], rng) | mcnemar(ok["catch"], ok[other])
    clean = [np.load(data / job / "none" / f"clean_{n}.npz") for n in np.array(seeds)[ok["none"]]]
    out["false_alarms"] = false_alarms(kinds[ok["none"]], [(e["catch_over_threshold"], e["physics_over_threshold"]) for e in clean], rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--count", type=int)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        text = json.dumps(table(args.job), indent=1)
        (Path(__file__).with_name("results") / f"{args.job}_placebo.json").write_text(text)
        print(text)
    else:
        record(args.job, args.count)


if __name__ == "__main__":
    main()
