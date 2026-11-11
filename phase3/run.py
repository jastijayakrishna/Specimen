"""Phase 3: the robot practises on scenarios it makes itself, then is tested on mishaps it never practised. CPU simulator.

  python -m phase3.run PickCube-v1 --practice 5000           # can be stopped and started again
  python -m phase3.run PickCube-v1 --practice 5000 --test    # then the test; writes phase3/results/<job>_rules2_learner0.json
  python -m phase3.run PickCube-v1 --practice 5000 --test --learner 1     # an independent learner on its own scenarios

Practice. Each run gets a changed world (phase3/scenarios.py) and a self-made mishap (phase3/sabotage.py), the
16 pairs in turn; the robot is not told which. When its alarm fires it tries a fix. The fix counts as good when
the job then got done with no force at the hand, from the fix's first step on, above twice the largest the
robot felt in its normal runs. "Done" is the one thing the robot is told (the simulator's success check); what
went wrong and which fix suits it, it finds out itself. The learner (phase3/learner.py) learns after every run.
Also logged: whether the robot ended the run holding the object, which is as far as feel alone can judge "done".
Saved runs are replayed into the learner in order, so stopping and starting changes nothing.

Test. The learner is frozen and decides as on duty, on phase 2's seeds (the simulator's bump and drop, which it
never practised; needs the runs of `python -m phase2.run`) and on the same mishaps in changed worlds.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from catch.detectors.features import command_features, feel_features
from catch.sense.errors import FULLY_CLOSED_M
from catch.world import SIM_HZ, seed
from phase2 import report                    # importing phase2 puts scripts/ on the path, for pilot_eval
from phase2.fixes import FIXES
from phase2.monitor import K, build
from phase2.run import DATA as PHASE2, LIMIT, episode, setup
from phase3 import sabotage, scenarios
from phase3.learner import Learner
import pilot_eval as pe

RULES = "rules2"        # the first rules (data/phase3/PickCube-v1) picked scenarios by their alarm rate and blamed a fix for force from the alarm row on
DATA = Path("data/phase3") / RULES
CELLS = [f"{world}, {spoil}" for world in scenarios.KINDS for spoil in sabotage.KINDS]
TEST_RUNS, WORLD_RUNS = 300, 150            # per set: on phase 2's seeds, and in changed worlds


def features(s, row):
    """What the robot felt and commanded up to the alarm: the inputs of the gripper-only Catch networks."""
    return np.concatenate([feel_features(s, use_arm=False)[row], command_features(s)[row]])


def judged(s, n, fix_row, force_limit):
    """The robot's own verdict on a finished run of n rows: (holding through the last second, hard contact from the fix's first row on).

    Holding: the gripper was told to close throughout and its fingers stayed apart (the median width, because one
    reading is as noisy as the 0.5 mm that the detectors' "grasped" flag tests for)."""
    last = slice(n - SIM_HZ, n)
    holding = s["close_cmd"][last].all() and np.median(s["width"][last]) > FULLY_CLOSED_M
    return bool(holding), bool(np.linalg.norm(s["force"][fix_row:n, :3], axis=1).max() > force_limit)


def save(path, e):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{os.getpid()}.tmp.{path.name}")     # learners run side by side and share the plain changed-world runs
    np.savez_compressed(tmp, **e)
    tmp.replace(path)


def practise(n, job, k, sim, monitor, learner, force_limit):
    path, i = DATA / job / f"learner{k}" / "practice" / f"{n}.npz", 1000 + 20_000 * k + n     # every learner has its own seeds
    if path.exists():
        e = dict(np.load(path))
    else:
        env, rec, ppo = sim
        rng, tried = np.random.default_rng(seed("practice", job, 1000 + i)), {}
        world, spoil = CELLS[n % len(CELLS)].split(", ")
        policy = sabotage.Sabotage(scenarios.World(ppo, env, world, rng), spoil, rng, rec)

        def choose(row, name):
            tried.update(x=features(monitor.sensed, row), fix_row=len(rec.rows["q"]))      # the fix's first action shapes the rows from here on
            return learner.explore(name, tried["x"], rng)
        run = episode(env, rec, policy, job, "clean", i, monitor, choose)
        e = {k: run[k] for k in ("ok", "steps", "alarm_row", "alarm_name", "fix", "fix_steps")} | policy.log() | policy.policy.log()
        if e["alarm_row"] >= 0:
            monitor.check(rec)                                   # senses the finished run
            holding, hard = judged(monitor.sensed, len(run["q"]), tried["fix_row"], force_limit)
            e.update(tried, holding=holding, hard_contact=hard)
        save(path, e)
    if e["alarm_row"] >= 0:
        learner.learn(str(e["alarm_name"]), e["x"], str(e["fix"]), bool(e["ok"]) and not bool(e["hard_contact"]))
    return e


def arms(job, k, practice) -> dict:
    """Where the test runs are kept: the learner's by how many runs it had practised, so that another state of it is never read as this one."""
    return {"learned": DATA / job / f"learner{k}" / f"learned_{practice}", "learned_world": DATA / job / f"learner{k}" / f"learned_world_{practice}",
            "none_world": DATA / job / "none_world"}


def test(job, k, practice, sim, monitor, learner):
    """Record the frozen learner, which practised `practice` runs, on phase 2's seeds, and it and the plain policy in changed worlds."""
    env, rec, ppo = sim

    def best(row, name):
        return learner.best(name, features(monitor.sensed, row))
    for arm, folder in arms(job, k, practice).items():
        for name in report.SETS if arm == "learned" else ("drop", "bump"):
            for i in range(TEST_RUNS if arm == "learned" else WORLD_RUNS):
                path = folder / f"{name}_{i}.npz"
                if path.exists():
                    continue
                policy = ppo
                if arm != "learned":
                    rng = np.random.default_rng(seed("practice", job, 1000 + i) + 2)
                    policy = scenarios.World(ppo, env, scenarios.KINDS[1 + i % 3], rng)
                learned = arm != "none_world"
                e = episode(env, rec, policy, job, name, i, monitor if learned else None, best if learned else None)
                save(path, e)


def compare(name, folders, rng):
    """One set: successes per arm on the seeds every arm ran (for a mishap: where it landed in the first arm), and the learner against each."""
    runs = {arm: report.load(folder, name) for arm, folder in folders.items()}
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    seeds = [i for i in seeds if name == "clean" or runs[next(iter(folders))][i]["mishap_applied"]]
    ok = {arm: np.array([runs[arm][i]["ok"] for i in seeds], dtype=bool) for arm in folders}
    out = {"counted": len(seeds)} | {arm: int(ok[arm].sum()) for arm in folders}
    if seeds:
        out |= {f"learned_vs_{arm}": report.paired(ok["learned"], ok[arm], rng) for arm in folders if arm != "learned"}
    return out


def tables(job, k, practice, learner):
    decided, folder, rng = [e for e in practice if e["alarm_row"] >= 0], arms(job, k, len(practice)), np.random.default_rng(0)
    plain = {arm: PHASE2 / job / arm for arm in ("none", "timer", "home", "lift")} | {"learned": folder["learned"]}
    changed = {"none": folder["none_world"], "learned": folder["learned_world"]}
    return {"practice": {
                "runs": len(practice), "decisions": len(decided), "networks_trusted": learner.trusted,
                "decisions_by_scenario": {cell: sum(f'{e["world"]}, {e["sabotage"]}' == cell for e in decided) for cell in CELLS},
                "holding_at_the_end_agrees_with_job_done": float(np.mean([bool(e["holding"]) == bool(e["ok"]) for e in decided])),
                "hard_contact_by_fix": {fix: float(np.mean([bool(e["hard_contact"]) for e in decided if e["fix"] == fix])) for fix in FIXES},
                "tries_by_failure_name": {name: dict(zip(FIXES, counts.sum(axis=1).astype(int).tolist())) for name, counts in learner.table.counts.items()},
                "duty_choice_by_failure_name": {name: learner.table.best(name) for name in learner.table.counts}},
            "test": {name: compare(name, plain, rng) for name in report.SETS},
            "test_in_changed_worlds": {name: compare(name, changed, rng) for name in ("drop", "bump")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--practice", type=int, required=True, help="practice runs; saved ones are replayed, the rest are run")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--learner", type=int, default=0)
    args = ap.parse_args()
    job, k = args.job, args.learner
    monitor, sim = build(job, LIMIT), setup(job)
    force_limit = 2 * max(np.linalg.norm(s["force"][:, :3], axis=1).max() for e, s, _ in pe.episodes(job, "calib", K) if e["success"][-1])
    learner, practice = Learner(tuple(FIXES)), []
    for n in range(args.practice):
        practice.append(practise(n, job, k, sim, monitor, learner, force_limit))
        if (n + 1) % 100 == 0:
            print(f"{job} learner {k}: {n + 1} practice runs, {len(learner.memory)} decisions, networks trusted: {learner.trusted}", flush=True)
    if args.test:
        test(job, k, args.practice, sim, monitor, learner)
        out = tables(job, k, practice, learner)
        path = Path(__file__).with_name("results") / f"{job}_{RULES}_learner{k}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
